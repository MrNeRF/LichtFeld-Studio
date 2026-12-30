/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "trainer.hpp"
#include "components/bilateral_grid.hpp"
#include "components/calibration_correction.hpp"
#include "components/capture_sessions.hpp"
#include "components/holdout_appearance.hpp"
#include "components/ppisp.hpp"
#include "components/ppisp_controller_pool.hpp"
#include "components/ppisp_file.hpp"
#include "components/temporal_motion_state.hpp"
#include "core/assert.hpp"
#include "core/camera_frame_normalizer.hpp"
#include "core/camera_raw.hpp"
#include "core/camera_training.hpp"
#include "core/camera_views.hpp"
#include "core/checked_arithmetic.hpp"
#include "core/checkpoint_format.hpp"
#include "core/environment.hpp"
#include "core/event_bridge/command_api.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/exif.hpp"
#include "core/gpu_device_runtime.hpp"
#include "core/image_io.hpp"
#include "core/image_loader.hpp"
#include "core/lazy_direct_storage.hpp"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/native_fs.hpp"
#include "core/native_lens.hpp"
#include "core/number_format.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "core/provenance.hpp"
#include "core/scene.hpp"
#include "core/shared_image_ops.hpp"
#include "core/skybox_shell.hpp"
#include "core/splat_data_transform.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_completion.hpp"
#include "core/tensor_execution.hpp"
#include "core/tensor_label.hpp"
#include "depth_anchor_cache.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "io/cache_image_loader.hpp"
#include "io/capture_omit_filter.hpp"
#include "io/filesystem_utils.hpp"
#include "io/project_container.hpp"
#include "io/project_document.hpp"
#include "io/project_recovery.hpp"
#include "io/scene_chapter_adapter.hpp"
#include "io/splat_chapter.hpp"
#include "io/video/video_color.hpp"
#include "lfs/training/blur_tolerant_ssim.hpp"
#include "lfs/training/joint_adam_codec.hpp"
#include "lfs/training/live_model_mutation_guard.hpp"
#include "lfs/training/morton_reorder.hpp"
#include "lfs/training/ops/blob.hpp"
#include "lfs/training/ops/extensions.hpp"
#include "lfs/training/ops/fast_services.hpp"
#include "lfs/training/ops/gsplat_services.hpp"
#include "lfs/training/perf_bench.hpp"
#include "lfs/training/screen_share.cuh"
#include "lfs/training/sh_value_codec.hpp"
#include "lfs/training/splat_shape.hpp"
#include "lfs/training/vram_ledger.hpp"
#include "losses/losses.hpp"
#include "mask_images.hpp"
#include "mask_policy.hpp"
#include "metrics/eval_mask.hpp"
#include "noise_infill.hpp"
#include "normal_auto_generate.hpp"
#include "ops/roi_masks.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "preprocessing/lens_priors.hpp"
#include "prior_window.hpp"
#include "python/runner.hpp"
#include "rasterization/fast_rasterizer.hpp"
#include "rasterization/lens_domain.hpp"
#include "strategies/istrategy.hpp"
#include "strategies/mcmc.hpp"
#include "strategies/strategy_factory.hpp"
#include "strategies/strategy_utils.hpp"
#include "training/control/control_boundary.hpp"
#include "training/training_setup.hpp"
#include "training_cropbox_mask.hpp"

#include <bit>
#include <cstdint>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <utility>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <format>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <sys/resource.h>
#endif
#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace lfs::training {

    lfs::Status expand_camera_views(const lfs::core::Scene& scene,
                                    std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
                                    std::unordered_map<int, int>* legacy_uids) {
        using lfs::core::Camera;
        using lfs::core::kPanoramaViewCount;
        auto photographs = scene.getAllCameras();
        int64_t first = 0;
        for (const auto& camera : photographs)
            first = std::max(first, int64_t{camera->uid()} + 1);
        // Every scene photograph that is split, trained or not, takes a block of exactly its view count after the
        // largest scene uid, in ascending uid order: the ids depend on the scene alone, so a resumed run rebuilds them.
        std::ranges::sort(photographs, {}, [](const auto& camera) { return camera->uid(); });
        std::unordered_map<const Camera*, std::pair<int64_t, std::vector<lfs::core::PinholeView>>> blocks;
        int64_t next = first;
        for (const auto& camera : photographs) {
            const auto model = camera->camera_model_type();
            float lens_limit = 0;
            if (model == core::CameraModelType::FISHEYE || model == core::CameraModelType::THIN_PRISM_FISHEYE)
                lens_limit = preprocessing::lens_max_angle(preprocessing::make_lens_camera(*camera));
            auto plan = plan_camera_views(*camera, lens_limit);
            if (plan.empty())
                continue;
            if (camera->uid() < 0 || next + static_cast<int64_t>(plan.size()) - 1 > std::numeric_limits<int>::max())
                return lfs::Status::failure(lfs::make_error({.code = lfs::ErrorCode::BoundsViolation,
                                                             .domain = lfs::ErrorDomain::Training,
                                                             .user_message = "View camera UIDs exceed the supported range.",
                                                             .detection = LFS_SOURCE_SITE_CURRENT()}));
            const auto count = static_cast<int64_t>(plan.size());
            blocks.emplace(camera.get(), std::pair{next, std::move(plan)});
            next += count;
        }
        std::vector<std::shared_ptr<Camera>> expanded;
        expanded.reserve(cameras.size());
        size_t sources = 0, faces = 0;
        int min_size = std::numeric_limits<int>::max(), max_size = 0;
        for (const auto& camera : cameras) {
            const auto block = blocks.find(camera.get());
            if (block == blocks.end()) {
                expanded.push_back(camera);
                continue;
            }
            const auto& [uid, plan] = block->second;
            const auto views = make_camera_views(*camera, plan, static_cast<int>(uid));
            if (legacy_uids) {
                // The ids checkpoints of earlier versions index the per-camera state of these views by.
                const int64_t legacy = first + int64_t{kPanoramaViewCount} * camera->uid();
                for (const auto& view : views)
                    if (const int64_t id = legacy + (view->uid() - uid);
                        id != view->uid() && id <= std::numeric_limits<int>::max())
                        legacy_uids->emplace(view->uid(), static_cast<int>(id));
            }
            expanded.insert(expanded.end(), views.begin(), views.end());
            for (const auto& view : views) {
                min_size = std::min({min_size, view->camera_width(), view->camera_height()});
                max_size = std::max({max_size, view->camera_width(), view->camera_height()});
            }
            ++sources;
            faces += views.size();
        }
        if (sources) {
            cameras = std::move(expanded);
            const auto size = min_size == max_size ? std::to_string(min_size) : std::format("{}-{}", min_size, max_size);
            LOG_INFO("Split {} photographs into {} pinhole views (face size {} px)", sources, faces, size);
        }
        return {};
    }

    namespace {
        // Extra free VRAM densification keeps after each recovered OOM.
        constexpr size_t kOomRecoveryReserveBytes = size_t{256} << 20;
        // Longest pause between retries of a step that keeps running out of VRAM.
        constexpr int kMaxStepOomBackoffMs = 2000;

        [[nodiscard]] float camera_derived_frame_scale(
            const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras) {
            std::vector<lfs::core::CameraPoseForScale> poses;
            poses.reserve(cameras.size());
            for (const auto& camera : cameras) {
                if (!camera)
                    continue;
                auto position = camera->cam_position().cpu().contiguous();
                auto rotation = camera->R().cpu().contiguous();
                poses.push_back({.center = {position.ptr<float>()[0], position.ptr<float>()[1],
                                            position.ptr<float>()[2]},
                                 .up = lfs::core::camera_up_from_cv_rotation(rotation.ptr<float>())});
            }
            return static_cast<float>(lfs::core::camera_frame_scale(poses));
        }

        constexpr int CAMERA_LOSS_PUBLISH_INTERVAL = 16;

        // Streak of iterations without a visible primitive after which a finite
        // model is declared degenerate (every camera several times over).
        constexpr int INVISIBLE_ITERATION_LIMIT = 1000;
        // Datasets with at most this share of non-JPEG images take the JPEG hot path.
        constexpr float NON_JPEG_THRESHOLD = 0.1f;
        constexpr size_t JPEG_HOT_DECODER_POOL_SIZE = 2;

        // One spelling per project file: relative, symlinked and "../" paths to the same container compare equal.
        [[nodiscard]] std::filesystem::path normalize_project_path(const std::filesystem::path& p) {
            std::error_code error;
            const auto absolute = std::filesystem::absolute(p, error);
            if (error)
                return p.lexically_normal();
            const auto resolved = lfs::core::native_fs::weakly_canonical(absolute, error);
            return error ? p.lexically_normal() : resolved.lexically_normal();
        }

        // Name of the first float parameter holding NaN or Inf. Two scalar readbacks
        // per tensor, so it only runs off the per-step path.
        [[nodiscard]] std::optional<std::string_view> first_non_finite_parameter(
            const lfs::core::SplatData& model) {
            const std::array<std::pair<std::string_view, const lfs::core::Tensor*>, 6> parameters{{
                {"means", &model.means()},
                {"scaling", &model.scaling_raw()},
                {"rotation", &model.rotation_raw()},
                {"opacity", &model.opacity_raw()},
                {"sh0", &model.sh0()},
                {"shN", &model.shN()},
            }};
            for (const auto& [name, tensor] : parameters) {
                if (tensor->is_valid() && tensor->numel() > 0 &&
                    tensor->dtype() == lfs::core::DataType::Float32 &&
                    (tensor->has_nan() || tensor->has_inf())) {
                    return name;
                }
            }
            return std::nullopt;
        }

        [[nodiscard]] lfs::Error project_snapshot_error(
            const lfs::ErrorCode code,
            std::string detail,
            const lfs::core::SourceSite source) {
            return lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::Training,
                .user_message =
                    "The training project snapshot could not be saved.",
                .detail = std::move(detail),
                .detection = source,
            });
        }

        [[nodiscard]] lfs::Error training_parameter_update_error(
            std::string message,
            const lfs::core::SourceSite source) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Training,
                .user_message = message,
                .detail = "Rejected invalid training parameter update: " + message,
                .detection = source,
            });
        }

        // Dataset-level normal-prior convention resolution. Prior maps come in
        // several flavors (camera-space OpenCV/OpenGL, world-space in the
        // renderer's frame, linear or sRGB-encoded); wrong assumptions feed the
        // loss targets that are tens of degrees off everywhere. Both axes are
        // resolved from data: gamma by unit-norm deviation, frame by visibility
        // consistency (a visible surface must satisfy n_cam . ray < 0 at its
        // own pixel — an n_z test alone is ambiguous at wide FOV).
        struct NormalPriorConvention {
            bool usable = false;
            bool srgb = false;
            bool flip_yz = false;
            bool world_space = false;
            std::array<float, 9> world_rotation{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
            float score = -1.0f;
            std::string description = "unresolved";
        };

        struct NormalPriorDecodedView {
            std::vector<std::array<float, 3>> normals;
            std::vector<std::array<float, 3>> rays;
            std::array<float, 9> w2c{};
        };

        [[nodiscard]] std::array<float, 9> camera_w2c_rotation_array(const lfs::core::Camera& cam) {
            std::array<float, 9> result{};
            auto R_cpu = cam.R().cpu().contiguous();
            auto R_acc = R_cpu.accessor<float, 2>();
            for (size_t row = 0; row < 3; ++row) {
                for (size_t col = 0; col < 3; ++col) {
                    result[row * 3 + col] = R_acc(row, col);
                }
            }
            return result;
        }

        [[nodiscard]] std::array<float, 3> apply_rotation(
            const std::array<float, 9>& m, const std::array<float, 3>& v) {
            return {m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
                    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
                    m[6] * v[0] + m[7] * v[1] + m[8] * v[2]};
        }

        // The 24 proper signed-permutation rotations: every axis-convention
        // difference between a renderer world frame and the reconstruction
        // world frame (e.g. Blender z-up vs COLMAP y-down) is one of these.
        [[nodiscard]] std::vector<std::array<float, 9>> proper_signed_permutations() {
            constexpr int kPermutations[6][3] = {
                {0, 1, 2},
                {0, 2, 1},
                {1, 0, 2},
                {1, 2, 0},
                {2, 0, 1},
                {2, 1, 0}};
            constexpr int kPermutationSign[6] = {1, -1, -1, 1, 1, -1};
            std::vector<std::array<float, 9>> rotations;
            rotations.reserve(24);
            for (int p = 0; p < 6; ++p) {
                for (int sign_bits = 0; sign_bits < 8; ++sign_bits) {
                    const int signs[3] = {
                        (sign_bits & 1) ? -1 : 1,
                        (sign_bits & 2) ? -1 : 1,
                        (sign_bits & 4) ? -1 : 1};
                    if (kPermutationSign[p] * signs[0] * signs[1] * signs[2] != 1) {
                        continue;
                    }
                    std::array<float, 9> m{};
                    for (int row = 0; row < 3; ++row) {
                        m[row * 3 + kPermutations[p][row]] = static_cast<float>(signs[row]);
                    }
                    rotations.push_back(m);
                }
            }
            return rotations;
        }

        [[nodiscard]] std::string describe_axis_rotation(const std::array<float, 9>& m) {
            constexpr char kAxes[3] = {'x', 'y', 'z'};
            std::string out = "[";
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 3; ++col) {
                    const float v = m[row * 3 + col];
                    if (v != 0.0f) {
                        if (v < 0.0f) {
                            out += '-';
                        }
                        out += kAxes[col];
                    }
                }
                out += (row < 2) ? ", " : "]";
            }
            return out;
        }

        [[nodiscard]] float score_normal_prior_frame(
            const std::vector<NormalPriorDecodedView>& views,
            const bool flip_yz,
            const std::array<float, 9>* world_rotation) {
            size_t total = 0;
            size_t facing = 0;
            for (const auto& view : views) {
                for (size_t i = 0; i < view.normals.size(); ++i) {
                    std::array<float, 3> n = view.normals[i];
                    if (flip_yz) {
                        n[1] = -n[1];
                        n[2] = -n[2];
                    }
                    if (world_rotation) {
                        n = apply_rotation(view.w2c, apply_rotation(*world_rotation, n));
                    }
                    const auto& ray = view.rays[i];
                    ++total;
                    if (n[0] * ray[0] + n[1] * ray[1] + n[2] * ray[2] < 0.0f) {
                        ++facing;
                    }
                }
            }
            return total > 0 ? static_cast<float>(facing) / static_cast<float>(total) : -1.0f;
        }

        [[nodiscard]] NormalPriorConvention resolve_normal_prior_convention(
            const std::vector<const lfs::core::Camera*>& cameras,
            const lfs::core::param::NormalLossSpace forced_space) {
            constexpr size_t kProbeViews = 16;
            constexpr size_t kProbeSamplesPerView = 4096;
            constexpr float kMinValidNormSq = 0.25f;
            constexpr float kMaxUnitNormDeviation = 0.3f;
            constexpr float kMinAcceptScore = 0.9f;

            NormalPriorConvention result;

            std::vector<float> deviation_linear;
            std::vector<float> deviation_srgb;
            struct RawView {
                std::vector<lfs::core::NormalPriorSample> samples;
                const lfs::core::Camera* cam = nullptr;
            };

            // The probe reads decode full-resolution PNGs (~tens of ms each) and
            // are independent, so fan them out; the serial version dominated
            // training startup on large scenes.
            std::vector<const lfs::core::Camera*> probe_cams;
            const size_t stride = std::max<size_t>(1, cameras.size() / kProbeViews);
            for (size_t i = 0; i < cameras.size() && probe_cams.size() < kProbeViews; i += stride) {
                const auto* cam = cameras[i];
                if (cam->camera_width() <= 0 || cam->camera_height() <= 0 ||
                    (cam->camera_model_type() != core::CameraModelType::EQUIRECTANGULAR &&
                     (cam->focal_x() <= 0.0f || cam->focal_y() <= 0.0f))) {
                    continue;
                }
                probe_cams.push_back(cam);
            }

            std::vector<std::future<std::vector<lfs::core::NormalPriorSample>>> probe_futures;
            probe_futures.reserve(probe_cams.size());
            for (const auto* cam : probe_cams) {
                probe_futures.push_back(std::async(std::launch::async, [cam] {
                    return lfs::core::sample_normal_prior_pixels(cam->normal_path(), kProbeSamplesPerView);
                }));
            }

            std::vector<RawView> raw_views;
            raw_views.reserve(probe_cams.size());
            for (size_t idx = 0; idx < probe_cams.size(); ++idx) {
                auto samples = probe_futures[idx].get();
                std::erase_if(samples, [](const auto& s) {
                    return lfs::core::is_neutral_normal_prior(s.r, s.g, s.b);
                });
                if (samples.empty()) {
                    continue;
                }
                for (const auto& s : samples) {
                    const float lx = s.r * 2.0f - 1.0f;
                    const float ly = s.g * 2.0f - 1.0f;
                    const float lz = s.b * 2.0f - 1.0f;
                    const float sx = lfs::core::srgb_encoding_to_linear(s.r) * 2.0f - 1.0f;
                    const float sy = lfs::core::srgb_encoding_to_linear(s.g) * 2.0f - 1.0f;
                    const float sz = lfs::core::srgb_encoding_to_linear(s.b) * 2.0f - 1.0f;
                    const float norm_lin_sq = lx * lx + ly * ly + lz * lz;
                    const float norm_srgb_sq = sx * sx + sy * sy + sz * sz;
                    if (norm_lin_sq >= kMinValidNormSq) {
                        deviation_linear.push_back(std::abs(std::sqrt(norm_lin_sq) - 1.0f));
                    }
                    if (norm_srgb_sq >= kMinValidNormSq) {
                        deviation_srgb.push_back(std::abs(std::sqrt(norm_srgb_sq) - 1.0f));
                    }
                }
                raw_views.push_back(RawView{std::move(samples), probe_cams[idx]});
            }
            if (raw_views.empty() || (deviation_linear.empty() && deviation_srgb.empty())) {
                result.description = "no probeable normal maps";
                return result;
            }

            const auto median_of = [](std::vector<float>& values) {
                if (values.empty()) {
                    return std::numeric_limits<float>::infinity();
                }
                const size_t mid = values.size() / 2;
                std::nth_element(values.begin(), values.begin() + mid, values.end());
                return values[mid];
            };
            const float median_linear = median_of(deviation_linear);
            const float median_srgb = median_of(deviation_srgb);
            result.srgb = median_srgb < median_linear;
            const float best_deviation = result.srgb ? median_srgb : median_linear;
            if (best_deviation > kMaxUnitNormDeviation) {
                result.description = "pixels are not unit normals under linear or sRGB decoding";
                return result;
            }

            std::vector<NormalPriorDecodedView> views;
            views.reserve(raw_views.size());
            for (const auto& raw : raw_views) {
                NormalPriorDecodedView view;
                view.w2c = camera_w2c_rotation_array(*raw.cam);
                const auto lens = preprocessing::make_lens_camera(*raw.cam);
                view.normals.reserve(raw.samples.size());
                view.rays.reserve(raw.samples.size());
                // Normal maps sit on the photograph's grid: through a fisheye or distorted pinhole lens each sample
                // faces along its calibrated inverse ray, not the ideal pinhole ray (x, y, 1). A distorted pinhole
                // FastGS projects inverts on the unfolded lens domain it renders, where gsplat's OpenCV solve can
                // settle on a folded ray.
                std::vector<float> lens_rays;
                const auto* const lens_ops = training_op_extensions(core::default_gpu_backend()).lens;
                if (const auto native = core::resolve_native_lens(*raw.cam);
                    lens_ops != nullptr && native && native->kind == core::ProjectionKind::DistortedPerspective) {
                    const auto params = native_lens_params(*raw.cam, *native);
                    lens_rays.reserve(3 * raw.samples.size());
                    for (const auto& s : raw.samples) {
                        std::array<float, 3> ray{};
                        if (!lens_ops->unproject(params, native->domain_limit, s.u * params.src_width,
                                                 s.v * params.src_height, ray))
                            ray.fill(std::numeric_limits<float>::quiet_NaN());
                        lens_rays.insert(lens_rays.end(), ray.begin(), ray.end());
                    }
                } else if (raw.cam->camera_model_type() != core::CameraModelType::PINHOLE || raw.cam->has_distortion()) {
                    std::vector<float> xy;
                    xy.reserve(2 * raw.samples.size());
                    for (const auto& s : raw.samples)
                        xy.insert(xy.end(), {s.u * lens.width, s.v * lens.height});
                    const auto pixels = core::Tensor::from_vector(xy, {raw.samples.size(), 2}, core::Device::GPU);
                    auto rays = core::Tensor::empty({raw.samples.size(), 3}, core::Device::GPU);
                    preprocessing::lens_rays_at(lens, pixels, rays);
                    lens_rays = rays.to_vector();
                }
                for (size_t i = 0; i < raw.samples.size(); ++i) {
                    if (!lens_rays.empty() && !std::isfinite(lens_rays[3 * i]))
                        continue;
                    const auto& s = raw.samples[i];
                    std::array<float, 3> n;
                    if (result.srgb) {
                        n = {lfs::core::srgb_encoding_to_linear(s.r) * 2.0f - 1.0f,
                             lfs::core::srgb_encoding_to_linear(s.g) * 2.0f - 1.0f,
                             lfs::core::srgb_encoding_to_linear(s.b) * 2.0f - 1.0f};
                    } else {
                        n = {s.r * 2.0f - 1.0f, s.g * 2.0f - 1.0f, s.b * 2.0f - 1.0f};
                    }
                    if (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] < kMinValidNormSq) {
                        continue;
                    }
                    view.normals.push_back(n);
                    if (!lens_rays.empty()) {
                        view.rays.push_back({lens_rays[3 * i], lens_rays[3 * i + 1], lens_rays[3 * i + 2]});
                    } else {
                        view.rays.push_back({(s.u * lens.width - lens.cx) / lens.fx, (s.v * lens.height - lens.cy) / lens.fy, 1.0f});
                    }
                }
                if (!view.normals.empty()) {
                    views.push_back(std::move(view));
                }
            }
            if (views.empty()) {
                result.description = "no valid normal samples";
                return result;
            }

            struct Hypothesis {
                bool flip_yz = false;
                bool world_space = false;
                std::array<float, 9> world_rotation{};
                std::string description;
            };
            std::vector<Hypothesis> hypotheses;
            if (forced_space == lfs::core::param::NormalLossSpace::Auto ||
                forced_space == lfs::core::param::NormalLossSpace::CameraOpenCV) {
                hypotheses.push_back({false, false, {}, "camera-space OpenCV"});
            }
            if (forced_space == lfs::core::param::NormalLossSpace::Auto ||
                forced_space == lfs::core::param::NormalLossSpace::CameraOpenGL) {
                hypotheses.push_back({true, false, {}, "camera-space OpenGL"});
            }
            if (forced_space == lfs::core::param::NormalLossSpace::Auto ||
                forced_space == lfs::core::param::NormalLossSpace::World) {
                for (const auto& rotation : proper_signed_permutations()) {
                    hypotheses.push_back({false, true, rotation,
                                          "world-space, n_world = " + describe_axis_rotation(rotation) + " of prior"});
                }
            }

            const Hypothesis* best = nullptr;
            for (const auto& hypothesis : hypotheses) {
                const float score = score_normal_prior_frame(
                    views, hypothesis.flip_yz,
                    hypothesis.world_space ? &hypothesis.world_rotation : nullptr);
                if (score > result.score) {
                    result.score = score;
                    best = &hypothesis;
                }
            }
            if (best == nullptr) {
                result.description = "no frame hypothesis evaluated";
                return result;
            }

            result.flip_yz = best->flip_yz;
            result.world_space = best->world_space;
            if (best->world_space) {
                result.world_rotation = best->world_rotation;
            }
            result.description = best->description;
            const bool forced = forced_space != lfs::core::param::NormalLossSpace::Auto;
            result.usable = forced || result.score >= kMinAcceptScore;
            return result;
        }

        constexpr float kDepthLossFinalScale = 0.02f;
        constexpr float kDepthLossGradientTermWeight = 1.0f;

        [[nodiscard]] kernels::DepthPriorType depth_prior_from_mode(const std::string_view mode) {
            if (mode == "ssi-disparity") {
                return kernels::DepthPriorType::Disparity;
            }
            if (mode == "ssi-depth" || mode == "metric") {
                return kernels::DepthPriorType::Depth;
            }
            return kernels::DepthPriorType::Auto;
        }

        [[nodiscard]] bool depth_prior_mode_supported(const std::string_view mode) {
            return mode == "ssi" || mode == "ssi-disparity" || mode == "ssi-depth" || mode == "metric";
        }

        [[nodiscard]] bool is_metric_depth_mode(const std::string_view mode) {
            return lfs::core::param::is_metric_depth_mode(mode);
        }

        [[nodiscard]] const char* depth_prior_name(const kernels::DepthPriorType prior) {
            switch (prior) {
            case kernels::DepthPriorType::Disparity:
                return "ssi-disparity";
            case kernels::DepthPriorType::Depth:
                return "ssi-depth";
            case kernels::DepthPriorType::Auto:
            default:
                return "ssi";
            }
        }

        [[nodiscard]] const kernels::DepthAnchorCandidate* depth_anchor_candidate_for_prior(
            const kernels::DepthAnchor& anchor,
            const kernels::DepthPriorType prior) {
            switch (prior) {
            case kernels::DepthPriorType::Disparity:
                return &anchor.disparity;
            case kernels::DepthPriorType::Depth:
                return &anchor.depth;
            case kernels::DepthPriorType::Auto:
            default:
                return nullptr;
            }
        }

        void select_depth_anchor_candidate(
            kernels::DepthAnchor& anchor,
            const kernels::DepthPriorType prior,
            const kernels::DepthAnchorCandidate& candidate) {
            anchor.valid = candidate.valid;
            anchor.model = prior == kernels::DepthPriorType::Depth ? 1 : 0;
            anchor.scale = candidate.scale;
            anchor.shift = candidate.shift;
            anchor.corr = candidate.corr;
            anchor.samples = candidate.samples;
        }

        struct DepthAnchorCandidateStats {
            size_t count = 0;
            double abs_corr_sum = 0.0;

            void add(const kernels::DepthAnchorCandidate& candidate) {
                if (!candidate.valid) {
                    return;
                }
                ++count;
                abs_corr_sum += std::fabs(candidate.corr);
            }

            [[nodiscard]] double mean_abs_corr() const {
                return count > 0 ? abs_corr_sum / static_cast<double>(count) : 0.0;
            }
        };

        template <typename Entries>
        void add_tensor_entry(Entries& entries, std::string label, const lfs::core::Tensor& tensor) {
            const size_t bytes = tensor_reserved_bytes(tensor);
            if (bytes > 0) {
                entries.emplace_back(std::move(label), bytes);
            }
        }

        [[nodiscard]] bool live_vram_profiler_enabled() {
            return lfs::diagnostics::VramProfiler::instance().enabled();
        }

        void record_vram_entries(std::string_view scope,
                                 const std::vector<std::pair<std::string, size_t>>& entries) {
            for (const auto& [name, bytes] : entries) {
                record_vram_current(scope, name, bytes);
            }
        }

        void record_pipeline_vram_breakdown(const std::shared_ptr<lfs::io::PipelinedImageLoader>& loader) {
            if (!loader) {
                record_vram_current("io.pipeline", "output_queue.images", 0, true);
                record_vram_current("io.pipeline", "output_queue.masks", 0, true);
                record_vram_current("io.pipeline", "output_queue.depths", 0, true);
                record_vram_current("io.pipeline", "output_queue.normals", 0, true);
                record_vram_current("io.pipeline", "pending.images", 0, true);
                record_vram_current("io.pipeline", "pending.masks", 0, true);
                record_vram_current("io.pipeline", "pending.depths", 0, true);
                record_vram_current("io.pipeline", "pending.normals", 0, true);
                lfs::diagnostics::VramProfiler::instance().setGauge("vram.audit.io.decoded_frame_ring.bytes", 0.0);
                return;
            }

            const auto stats = loader->get_gpu_memory_stats();
            record_vram_current("io.pipeline", "output_queue.images", stats.output_image_bytes, true);
            record_vram_current("io.pipeline", "output_queue.masks", stats.output_mask_bytes, true);
            record_vram_current("io.pipeline", "output_queue.depths", stats.output_depth_bytes, true);
            record_vram_current("io.pipeline", "output_queue.normals", stats.output_normal_bytes, true);
            record_vram_current("io.pipeline", "pending.images", stats.pending_image_bytes, true);
            record_vram_current("io.pipeline", "pending.masks", stats.pending_mask_bytes, true);
            record_vram_current("io.pipeline", "pending.depths", stats.pending_depth_bytes, true);
            record_vram_current("io.pipeline", "pending.normals", stats.pending_normal_bytes, true);
            lfs::diagnostics::VramProfiler::instance().setGauge(
                "vram.audit.io.decoded_frame_ring.bytes", static_cast<double>(stats.total_bytes()));
        }

        void record_splat_vram_breakdown(const lfs::core::SplatData& splat) {
            std::vector<std::pair<std::string, size_t>> entries;
            add_tensor_entry(entries, "means", splat.means());
            add_tensor_entry(entries, "sh0", splat.sh0());
            add_tensor_entry(entries, "shN", splat.shN());
            add_tensor_entry(entries, "scaling", splat.scaling_raw());
            add_tensor_entry(entries, "rotation", splat.rotation_raw());
            add_tensor_entry(entries, "opacity", splat.opacity_raw());
            add_tensor_entry(entries, "deleted", splat.deleted());
            add_tensor_entry(entries, "densification_info", splat._densification_info);
            record_vram_entries("model.gaussians", entries);
        }

        void record_optimizer_vram_breakdown(const AdamOptimizer& optimizer) {
            lfs::diagnostics::VramProfiler::instance().setGauge(
                "vram.audit.tensor.cuda_direct_live_bytes",
                static_cast<double>(training_session_ops().direct_storage_live_bytes()));
            for (const auto type : AdamOptimizer::all_param_types()) {
                const auto* state = optimizer.get_state(type);
                if (!state) {
                    continue;
                }
                const std::string prefix =
                    type == ParamType::Means      ? "means"
                    : type == ParamType::Sh0      ? "sh0"
                    : type == ParamType::ShN      ? "shN"
                    : type == ParamType::Scaling  ? "scaling"
                    : type == ParamType::Rotation ? "rotation"
                                                  : "opacity";
                record_vram_tensor("optimizer.adam", prefix + ".grad", state->grad);
                record_vram_tensor("optimizer.adam", prefix + ".exp_avg", state->exp_avg);
            }
        }

        void syncTrainingSceneTopology(lfs::core::Scene* const scene,
                                       const lfs::core::SplatData& model,
                                       const bool notify_viewport = true) {
            if (!scene) {
                return;
            }
            scene->syncTrainingModelTopology(static_cast<size_t>(model.size()), notify_viewport);
        }

        size_t reported_gaussian_count(const lfs::core::SplatData& model) {
            const size_t count = model.size();
            return count - std::min(count, model.deleted_count() + noise_infill_rows(model));
        }

        template <typename Fn>
        class ScopeGuard {
        public:
            explicit ScopeGuard(Fn fn)
                : fn_(std::move(fn)) {}

            ScopeGuard(const ScopeGuard&) = delete;
            ScopeGuard& operator=(const ScopeGuard&) = delete;

            ScopeGuard(ScopeGuard&& other) noexcept
                : fn_(std::move(other.fn_)),
                  active_(other.active_) {
                other.active_ = false;
            }

            ScopeGuard& operator=(ScopeGuard&&) = delete;

            ~ScopeGuard() {
                if (active_) {
                    fn_();
                }
            }

            void release() noexcept { active_ = false; }

        private:
            Fn fn_;
            bool active_ = true;
        };

        template <typename Fn>
        ScopeGuard<Fn> makeScopeGuard(Fn fn) {
            return ScopeGuard<Fn>(std::move(fn));
        }

        // The driver gave up on the GPU: its memory is gone, and every further call on it fails.
        // Unused pool memory a refine may keep: 16 MiB below 4 GiB free, rising to 128 MiB from 8 GiB.
        [[nodiscard]] size_t topology_trim_threshold(const size_t free_bytes) {
            constexpr size_t MiB = size_t{1} << 20;
            constexpr size_t GiB = size_t{1} << 30;
            const size_t above = std::clamp(free_bytes, 4 * GiB, 8 * GiB) - 4 * GiB;
            return 16 * MiB + above / 4096 * 112;
        }

        [[nodiscard]] bool gpu_device_lost() {
            const auto device_lost = training_op_extensions(core::default_gpu_backend()).device_lost;
            return device_lost != nullptr && device_lost();
        }

        struct PipelineMemoryEstimate {
            size_t max_slot_bytes = 0;
            size_t max_rgb_bytes = 0;
            size_t max_downscale_decode_bytes = 0;
            bool has_sidecars = false;
        };

        [[nodiscard]] PipelineMemoryEstimate estimatePipelineMemory(
            const std::shared_ptr<CameraDataset>& dataset,
            const lfs::io::PipelinedLoaderConfig& config,
            const PipelinedAuxiliaryImageConfig& aux_config) {
            PipelineMemoryEstimate estimate;
            if (!dataset) {
                return estimate;
            }

            const int resize_factor = dataset->get_resize_factor();
            const int max_width = dataset->get_max_width();

            for (const auto& cam : dataset->get_cameras()) {
                if (!cam) {
                    continue;
                }

                size_t width = static_cast<size_t>(std::max(cam->image_width(), 0));
                size_t height = static_cast<size_t>(std::max(cam->image_height(), 0));
                if (width == 0 || height == 0) {
                    continue;
                }
                if (cam->is_undistort_prepared()) {
                    const auto grid = lfs::core::compute_undistort_grid(
                        cam->undistort_params(), resize_factor, max_width);
                    width = static_cast<size_t>(std::max(grid.width, 0));
                    height = static_cast<size_t>(std::max(grid.height, 0));
                } else if (!cam->image_size_loaded()) {
                    if (resize_factor > 1) {
                        width = std::max<size_t>(1, width / static_cast<size_t>(resize_factor));
                        height = std::max<size_t>(1, height / static_cast<size_t>(resize_factor));
                    }
                    if (max_width > 0) {
                        const size_t max_dim = std::max(width, height);
                        if (max_dim > static_cast<size_t>(max_width)) {
                            const double scale = static_cast<double>(max_width) / static_cast<double>(max_dim);
                            width = std::max<size_t>(1, static_cast<size_t>(std::lround(static_cast<double>(width) * scale)));
                            height = std::max<size_t>(1, static_cast<size_t>(std::lround(static_cast<double>(height) * scale)));
                        }
                    }
                }
                if (width == 0 || height == 0) {
                    continue;
                }

                // One in-flight cold request can hold the decoded output beside its
                // upload staging. Sixteen-bit sources become float32 RGB (12 B/px)
                // while retaining a uint16 RGB staging image (6 B/px). Eight-bit
                // requests retain uint8 RGB output and staging (3 B/px each).
                // An input LUT converts float32 RGB and caches losslessly via JPEG 2000:
                // 8-bit lossless encoding peaks at 33 B/px (u8 CHW 3 + f32 CHW 12 + f32 HWC 12 + u16 HWC 6; budgeted at 36 B/px),
                // and 16-bit color holds three float32 images and a uint16 one while rounding (54 B/px).
                const bool has_input_lut = dataset->get_input_lut() != nullptr;
                size_t bytes_per_pixel = has_input_lut ? (config.use_16bit_color ? size_t{54} : size_t{36})
                                                       : (config.use_16bit_color ? size_t{18} : size_t{6});
                const bool uses_alpha_mask = aux_config.use_alpha_as_mask && cam->has_alpha();
                const bool has_sidecar_mask = aux_config.load_masks && cam->has_mask();
                const bool loads_mask = has_sidecar_mask || uses_alpha_mask;
                if (loads_mask) {
                    bytes_per_pixel = lfs::core::saturating_add(bytes_per_pixel, sizeof(float));
                }
                if (uses_alpha_mask) {
                    // Splitting RGBA clones RGB (12 B/px) and alpha (4 B/px) alongside RGBA (16 B/px).
                    bytes_per_pixel = std::max(bytes_per_pixel, size_t{32});
                }
                const size_t pixels = lfs::core::saturating_multiply(width, height);
                const size_t rgb_bytes = lfs::core::saturating_multiply(pixels, config.use_16bit_color ? size_t{12} : size_t{3});
                estimate.max_rgb_bytes = std::max(estimate.max_rgb_bytes, rgb_bytes);
                size_t slot_bytes = lfs::core::saturating_multiply(pixels, bytes_per_pixel);
                if (!cam->is_undistort_prepared()) {
                    const size_t src_w = static_cast<size_t>(std::max(cam->camera_width(), cam->image_width()));
                    const size_t src_h = static_cast<size_t>(std::max(cam->camera_height(), cam->image_height()));
                    const size_t src_pixels = lfs::core::saturating_multiply(src_w, src_h);
                    if (src_pixels > pixels) {
                        if (has_input_lut) {
                            // Downscaled integer sources hold uint16 + float32 source (18 B/src-px RGB, 24 B/src-px RGBA)
                            // plus any retained full-res float32 TIFF mask and uint8 fill mask (+5 B/src-px) while
                            // Lanczos allocates the float32 resized output (12 B/out-px + optional 4 B/out-px mask/alpha).
                            const size_t src_bpp = lfs::core::saturating_add(
                                uses_alpha_mask ? size_t{24} : size_t{18},
                                has_sidecar_mask ? (sizeof(float) + sizeof(uint8_t)) : size_t{0});
                            const size_t out_bpp = size_t{12} + (loads_mask ? sizeof(float) : size_t{0});
                            const size_t decode_peak = lfs::core::saturating_add(
                                lfs::core::saturating_multiply(src_pixels, src_bpp),
                                lfs::core::saturating_multiply(pixels, out_bpp));
                            slot_bytes = std::max(slot_bytes, decode_peak);
                        } else {
                            // Full-resolution decode staging coexists with the resized Lanczos output
                            // across concurrent downscale slots (RGBA alpha-as-mask adds the 4th channel).
                            const size_t src_bpp = uses_alpha_mask
                                                       ? (config.use_16bit_color ? size_t{24} : size_t{4})
                                                       : (config.use_16bit_color ? size_t{18} : size_t{3});
                            const size_t out_bpp = uses_alpha_mask ? size_t{20} : size_t{15};
                            const size_t decode_bytes = lfs::core::saturating_add(
                                lfs::core::saturating_multiply(src_pixels, src_bpp),
                                lfs::core::saturating_multiply(pixels, out_bpp));
                            estimate.max_downscale_decode_bytes =
                                std::max(estimate.max_downscale_decode_bytes, decode_bytes);
                        }
                    }
                }
                if (cam->is_undistort_prepared()) {
                    // CPU/GPU undistortion stages full-resolution float32 HWC alongside CHW (24 B/px).
                    const auto& up = cam->undistort_params();
                    const size_t src_w = static_cast<size_t>(
                        std::max({up.src_width, cam->camera_width(), cam->image_width()}));
                    const size_t src_h = static_cast<size_t>(
                        std::max({up.src_height, cam->camera_height(), cam->image_height()}));
                    const size_t src_pixels = lfs::core::saturating_multiply(src_w, src_h);
                    slot_bytes = lfs::core::saturating_add(
                        slot_bytes, lfs::core::saturating_multiply(src_pixels, size_t{24}));
                    if (uses_alpha_mask) {
                        // Full-res RGBA split clones RGB (12 B/px) and alpha (4 B/px) alongside RGBA (16 B/px).
                        slot_bytes = std::max(
                            slot_bytes, lfs::core::saturating_multiply(src_pixels, size_t{32}));
                    }
                }
                const int target_w = static_cast<int>(
                    std::min<size_t>(width, static_cast<size_t>(std::numeric_limits<int>::max())));
                const int target_h = static_cast<int>(
                    std::min<size_t>(height, static_cast<size_t>(std::numeric_limits<int>::max())));
                if (aux_config.load_depths && cam->has_depth()) {
                    estimate.has_sidecars = true;
                    const auto depth_prior = cam->depth_prior_size();
                    slot_bytes = lfs::core::saturating_add(
                        slot_bytes, lfs::core::saturating_multiply(
                                        pipelined_prior_pixels(*cam, depth_prior, target_w, target_h),
                                        sizeof(float)));
                    estimate.max_downscale_decode_bytes = std::max(
                        estimate.max_downscale_decode_bytes,
                        pipelined_prior_downscale_decode_bytes(*cam, depth_prior, target_w, target_h, false));
                }
                if (aux_config.load_normals && cam->has_normal()) {
                    estimate.has_sidecars = true;
                    const auto normal_prior = cam->normal_prior_size();
                    // Cached normal decode retains float HWC input beside float CHW output.
                    slot_bytes = lfs::core::saturating_add(
                        slot_bytes, lfs::core::saturating_multiply(
                                        pipelined_prior_pixels(*cam, normal_prior, target_w, target_h),
                                        size_t{6} * sizeof(float)));
                    auto normal_ext = lfs::core::path_to_utf8(cam->normal_path().extension());
                    std::ranges::transform(normal_ext, normal_ext.begin(),
                                           [](const unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    const bool float_normal_source = normal_ext == ".tif" || normal_ext == ".tiff";
                    estimate.max_downscale_decode_bytes = std::max(
                        estimate.max_downscale_decode_bytes,
                        pipelined_prior_downscale_decode_bytes(
                            *cam, normal_prior, target_w, target_h, true, float_normal_source));
                }

                estimate.max_slot_bytes = std::max(estimate.max_slot_bytes, slot_bytes);
            }

            return estimate;
        }

        [[nodiscard]] bool has_non_jpeg_mask_files(const CameraDataset& dataset) {
            return std::ranges::any_of(dataset.get_cameras(), [](const auto& cam) {
                if (!cam || !cam->has_mask())
                    return false;
                const auto paths = cam->has_in_memory_mask() ? cam->extra_mask_paths() : cam->all_mask_paths();
                return std::ranges::any_of(paths, [](const std::filesystem::path& path) {
                    auto ext = lfs::core::path_to_utf8(path.extension());
                    std::ranges::transform(ext, ext.begin(),
                                           [](const unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    return !ext.empty() && ext != ".jpg" && ext != ".jpeg";
                });
            });
        }

        [[nodiscard]] lfs::io::PipelinedLoaderConfig tunePipelinedLoaderConfig(
            lfs::io::PipelinedLoaderConfig config,
            const std::shared_ptr<CameraDataset>& dataset,
            const PipelinedAuxiliaryImageConfig& aux_config) {
            const auto estimate = estimatePipelineMemory(dataset, config, aux_config);
            if (estimate.max_slot_bytes == 0) {
                config.decoder_pool_size = std::min(config.decoder_pool_size, config.jpeg_batch_size);
                return config;
            }

            const size_t free_bytes = lfs::core::gpu_backend_memory_info(config.backend).free_bytes;
            if (free_bytes == 0) {
                config.decoder_pool_size = std::min(config.decoder_pool_size, config.jpeg_batch_size);
                return config;
            }

            // Charge the entire resident RGB ring (target + two handoff positions)
            // separately from concurrent cold outputs, upload staging and sidecars.
            constexpr size_t MiB = 1024 * 1024;
            // With less free memory (a 10 GB card) large images keep the smallest pipeline.
            const bool roomy = free_bytes >= 10 * 1024 * MiB;
            const bool large_images = estimate.max_rgb_bytes >= 20 * MiB;
            const size_t budget_cap = estimate.has_sidecars || roomy ? 1024 * MiB : 512 * MiB;
            const size_t budget = std::min<size_t>(free_bytes / 8, budget_cap);
            size_t downscale_decoders =
                large_images && !roomy
                    ? size_t{1}
                    : std::clamp<size_t>(std::min(config.decoder_pool_size, config.jpeg_batch_size), 1, 2);
            size_t handoff = core::saturating_add(
                core::saturating_multiply(estimate.max_rgb_bytes, 2),
                core::saturating_multiply(estimate.max_downscale_decode_bytes, downscale_decoders));
            const size_t slot = core::saturating_add(estimate.max_slot_bytes, estimate.max_rgb_bytes);
            size_t slots = (budget - std::min(budget, handoff)) / slot;
            // When two full-resolution downscale decodes exceed the budget, cap at one decoder so
            // prefetch slots do not collapse unnecessarily.
            if (estimate.max_downscale_decode_bytes > 0 && downscale_decoders > 1 && slots < 2) {
                downscale_decoders = 1;
                handoff = core::saturating_add(
                    core::saturating_multiply(estimate.max_rgb_bytes, 2),
                    estimate.max_downscale_decode_bytes);
                slots = (budget - std::min(budget, handoff)) / slot;
                config.jpeg_batch_size = std::min<size_t>(config.jpeg_batch_size, 1);
                config.decoder_pool_size = std::min<size_t>(config.decoder_pool_size, 1);
            }
            const size_t roomy_target = estimate.has_sidecars ? 3 : 4;
            const size_t max_target = lfs::io::DECODE_FRAME_RING_CAPACITY - 2;
            const size_t wanted = roomy ? std::max(config.prefetch_count, roomy_target) : config.prefetch_count;
            size_t target = std::clamp<size_t>(std::min(wanted, slots), 1, max_target);
            // The loader raises its target up to ring - 2 while training waits for images. Every slot
            // up to `slots` fits the budget.
            size_t growth_target = roomy ? std::clamp<size_t>(slots, target, max_target) : target;
            if (large_images) {
                target = std::min<size_t>(target, roomy ? roomy_target : 2);
                growth_target = target;
                const size_t decoders = roomy ? std::min<size_t>(downscale_decoders, target) : 1;
                config.jpeg_batch_size = decoders;
                config.decoder_pool_size = decoders;
            }
            config.prefetch_count = target;
            config.decode_frame_ring_capacity = growth_target + 2;
            size_t cold_threads =
                estimate.has_sidecars
                    ? std::min<size_t>(config.cold_process_threads, std::max<size_t>(target, 3))
                    : std::min(config.cold_process_threads, target);
            const bool cold_work = estimate.has_sidecars || aux_config.load_masks ||
                                   aux_config.use_alpha_as_mask || large_images;
            if (roomy && cold_work) {
                // Workers share the images in flight, so threads beyond the target add no image memory.
                const size_t cold_floor =
                    aux_config.load_masks && has_non_jpeg_mask_files(*dataset)
                        ? 4
                        : std::min<size_t>(std::max<size_t>(target, 3), 4);
                cold_threads = std::max(cold_threads, cold_floor);
            }
            config.cold_process_threads = cold_threads;
            config.jpeg_batch_size = std::clamp<size_t>(config.jpeg_batch_size, 1, target);
            config.decoder_pool_size = std::clamp<size_t>(config.decoder_pool_size, 1, config.jpeg_batch_size);
            // Images decoded on the CPU keep their longer queue; training has a use for every one ready early.
            config.output_queue_size = std::min<size_t>(
                target, lfs::io::PipelinedImageLoader::decodes_on_gpu(config.backend) ? 2 : config.output_queue_size);
            if (!slots)
                LOG_WARN("Minimum image pipeline requires {:.1f} MiB, above {} MiB budget",
                         static_cast<double>(core::saturating_add(handoff, slot)) / MiB, budget / MiB);
            LOG_INFO("Image pipeline: target={}, ring={}, batch={}, decoder_pool={}, queue={}, cold_threads={}, "
                     "largest slot {:.1f} MiB, budget {} MiB",
                     target, config.decode_frame_ring_capacity, config.jpeg_batch_size, config.decoder_pool_size,
                     config.output_queue_size, config.cold_process_threads, static_cast<double>(slot) / MiB,
                     budget / MiB);

            return config;
        }

        PPISPRenderOverrides toRenderOverrides(const PPISPViewportOverrides& ov) {
            PPISPRenderOverrides r;
            r.exposure_offset = ov.exposure_offset;
            r.vignette_enabled = ov.vignette_enabled;
            r.vignette_strength = ov.vignette_strength;
            r.wb_temperature = ov.wb_temperature;
            r.wb_tint = ov.wb_tint;
            r.color_red_x = ov.color_red_x;
            r.color_red_y = ov.color_red_y;
            r.color_green_x = ov.color_green_x;
            r.color_green_y = ov.color_green_y;
            r.color_blue_x = ov.color_blue_x;
            r.color_blue_y = ov.color_blue_y;
            r.gamma_multiplier = ov.gamma_multiplier;
            r.gamma_red = ov.gamma_red;
            r.gamma_green = ov.gamma_green;
            r.gamma_blue = ov.gamma_blue;
            r.crf_toe = ov.crf_toe;
            r.crf_shoulder = ov.crf_shoulder;
            return r;
        }

        // Call only from a catch handler. A failed readback stays pending; reset it so the ring slot can be reused.
        template <typename Slot>
        void discard_loss_readback(Slot& slot, const std::string_view stage) {
            try {
                throw;
            } catch (const std::exception& e) {
                LOG_ERROR("Loss readback {} failed; discarding sample: {}", stage, e.what());
            } catch (...) {
                LOG_ERROR("Loss readback {} failed; discarding sample", stage);
            }
            slot.readback = lfs::core::TensorReadback{};
            slot.in_flight = false;
        }

        static_assert(sizeof(CameraLossRecord) == lfs::gpu_ops::CameraLossUpdate::kRecordBytes);

        // The losses of CameraLossHeatmapState, copied to the host.
        [[nodiscard]] std::vector<CameraLossRecord> camera_loss_records(const lfs::core::Tensor& host, const size_t slots) {
            std::vector<CameraLossRecord> records(slots);
            if (host.dtype() == lfs::core::DataType::UInt8) {
                LFS_ASSERT_MSG(host.numel() == slots * sizeof(CameraLossRecord), "One record per camera loss slot");
                std::memcpy(records.data(), host.data_ptr(), host.numel());
                return records;
            }
            const float* const values = host.ptr<float>();
            for (size_t slot = 0; slot < slots; ++slot) {
                records[slot].latest = values[slot];
                records[slot].ema = values[slots + slot];
            }
            return records;
        }

        // Names the GPU work of its scope for profilers.
        class GpuRange {
        public:
            explicit GpuRange(const char* const name) { lfs::core::push_gpu_range(name); }
            ~GpuRange() { lfs::core::pop_gpu_range(); }
            GpuRange(const GpuRange&) = delete;
            GpuRange& operator=(const GpuRange&) = delete;
        };
    } // namespace

    void Trainer::release_training_transient_state_at_boundary() {
        // These tensors are recreated lazily by train_step. Keep the model,
        // optimizer, evaluator, and source background image for resume.
        bg_mix_buffer_ = {};
        if (const auto* const lens = training_op_extensions(core::default_gpu_backend()).lens)
            lens->release_caches();
        random_bg_buffer_ = {};
        solid_penalty_grad_alpha_ = {};
        skybox_bg_buffer_ = {};
        eval_skybox_bg_buffer_ = {};
        skybox_black_bg_ = {};
        clearBackgroundImageCache();
        pipelined_mask_ = {};
        pipelined_depth_ = {};
        pipelined_normal_ = {};
        pipelined_prior_target_width_ = 0;
        pipelined_prior_target_height_ = 0;
        pipelined_depth_own_size_ = false;
        pipelined_normal_own_size_ = false;
        pipelined_normal_failed_ = false;
        pipelined_prior_step_hint_.reset();

        photo_saved_ = {};
        roi_report_photo_ = {};
        gsplat_saved_ = {};
        metrics_gsplat_saved_ = {};
        fast_saved_ = {};
        photo_loss_ = {};
        photo_grad_corrected_ = {};
        photo_grad_raw_ = {};
        bind_training_ops();
        loss_accumulator_ = {};
        fused_scale_reg_loss_ = {};
        fused_opacity_reg_loss_ = {};
        fused_erank_reg_loss_ = {};
        fused_dc_reg_loss_ = {};
        fused_sh_rest_reg_loss_ = {};
        color_variance_loss_ = {};
        cropbox_view_reject_ = {};
        cropbox_score_reject_ = {};
        cropbox_roi_rows_ = {};
        cropbox_camera_centres_ = {};
        depth_loss_scalar_ = {};
        depth_loss_grad_ = {};
        depth_loss_grad_alpha_ = {};
        depth_loss_partials_ = {};
        normal_loss_scalar_ = {};
        normal_loss_grad_ = {};
        normal_loss_partials_ = {};
        normal_consistency_scalar_ = {};
        normal_consistency_partials_ = {};
        normal_prior_depth_scalar_ = {};
        clear_lidar_buffers();
        if (strategy_) {
            strategy_->set_raw_support_mask({});
            strategy_->set_flat_class_mask({});
            strategy_->set_planar_surfel_mask({});
        }
        lidar_priors_.reset();
        roi_weight_map_ = {};
        roi_camera_rays_ = {};
        densification_error_map_ = {};
        clearEdgeWeightCache();
        clear_thin_structure_cache();
        gradient_residual_workspace_ = {};
        mask_preprocess_workspace_ = {};
    }

    Trainer::CameraLossHeatmapState::~CameraLossHeatmapState() = default;

    std::vector<CameraLossRecord> Trainer::CameraLossHeatmapState::read_losses() const {
        return camera_loss_records(losses_gpu.cpu().contiguous(), camera_uids.size());
    }

    void Trainer::cleanup() {
        LOG_DEBUG("Cleaning up trainer for re-initialization");

        // Stop any ongoing operations
        stop_requested_ = true;
        finish_project_writer();
        {
            std::lock_guard lock(
                project_snapshot_mutex_);
            project_step_regression_.reset();
        }

        // Sync callback stream to avoid race conditions
        if (callback_queue_) {
            try {
                callback_queue_->wait();
            } catch (const std::exception& e) { LOG_WARN("callback queue drain failed: {}", e.what()); }
        }
        callback_busy_ = false;

        // Reset all components
        progress_.reset();
        bilateral_grid_.reset();
        ppisp_.reset();
        ppisp_controller_pool_.reset();
        pose_refinement_.reset();
        calibration_correction_.reset();
        skybox_.reset();
        skybox_state_.store(SkyboxState::Off, std::memory_order_release);
        skybox_notice_.store(SkyboxNotice::None, std::memory_order_release);
        lidar_enclosed_random_bg_.store(false, std::memory_order_release);
        lidar_scene_enclosed_ = false;
        cached_lidar_up_axis_.reset();
        solid_bg_hole_sealing_enabled_.store(false, std::memory_order_release);
        user_edited_bg_ = false;
        skybox_disable_nullspace_reg_ = false;
        sky_capture_center_ = {0.0f, 0.0f, 0.0f};
        sky_capture_radius_ = 0.0f;
        clear_skybox_snapshot();
        skybox_bg_buffer_ = {};
        eval_skybox_bg_buffer_ = {};
        skybox_black_bg_ = {};
        ppisp_exif_exposure_mean_.reset();
        latest_evaluation_.reset();
        eval_ppisp_applied_.store(0);
        eval_ppisp_exif_.store(0);
        eval_ppisp_nearest_.store(0);
        popspa_controller_.reset();
        popspa_optimizer_.reset();
        popspa_dataset_validated_ = false;
        popspa_completed_iteration_.store(-1);
        evaluator_.reset();

        // Clear datasets (will be recreated)
        temporal_range_.reset();
        train_dataset_.reset();
        val_dataset_.reset();
        updateGTLoadConfigSnapshot();

        // Reset flags
        pause_requested_ = false;
        stop_requested_ = false;
        is_paused_ = false;
        {
            std::lock_guard<std::mutex> lock(params_mutex_);
            is_running_ = false;
        }
        ready_to_start_ = false;
        current_iteration_ = 0;
        current_loss_ = 0.0f;
        train_dataset_size_ = 0;
        last_morton_size_ = 0;
        last_morton_iter_ = 0;
        setCameraLossHeatmap(nullptr);
        releaseInitializationGlobals();

        LOG_DEBUG("Trainer cleanup complete");
    }

    int Trainer::get_regular_iterations() const {
        return static_cast<int>(getParams().optimization.iterations);
    }

    int Trainer::get_active_sparsify_steps() const {
        const auto params = getParams();
        return params.optimization.resolved_total_iterations() -
               static_cast<int>(params.optimization.iterations);
    }

    int Trainer::get_sparsity_boundary_iteration() const {
        return get_regular_iterations();
    }

    int Trainer::get_total_iterations() const {
        return get_regular_iterations() + get_active_sparsify_steps();
    }

    lfs::core::param::OptimizationParameters Trainer::get_runtime_optimization_params() const {
        // POPSpa runs after regular training with its own Adam, so the strategy
        // keeps the regular horizon and its LR decay.
        return getParams().optimization;
    }

    void Trainer::sync_strategy_optimization_params() {
        if (strategy_) {
            strategy_->set_optimization_params(get_runtime_optimization_params());
        }
    }

    namespace {
        // Content digest (two hashes and the size) of the mask file(s) every view of a photograph shares.
        std::optional<std::array<uint64_t, 3>> shared_mask_digest(const std::vector<core::Camera*>& views) {
            if (views.empty())
                return std::nullopt;
            const auto first_paths = views.front()->all_mask_paths();
            if (first_paths.empty() || !std::ranges::all_of(views, [&](const core::Camera* view) {
                    return !view->has_in_memory_mask() && view->all_mask_paths() == first_paths;
                }))
                return std::nullopt;
            uint64_t h1 = 14695981039346656037ULL;
            uint64_t h2 = 0x9e3779b97f4a7c15ULL;
            uint64_t total_bytes = 0;
            std::array<char, 8192> buf{};
            for (const auto& path : first_paths) {
                std::ifstream file;
                if (!core::open_file_for_read(path, std::ios::binary, file))
                    return std::nullopt;
                uint64_t file_bytes = 0;
                while (file.read(buf.data(), static_cast<std::streamsize>(buf.size())) || file.gcount() > 0) {
                    const auto n = static_cast<size_t>(file.gcount());
                    file_bytes += n;
                    for (size_t k = 0; k < n; ++k) {
                        const auto byte = static_cast<uint8_t>(buf[k]);
                        h1 = (h1 ^ byte) * 1099511628211ULL;
                        h2 = ((h2 << 7) | (h2 >> 57)) ^ (static_cast<uint64_t>(byte) * 0xbf58476d1ce4e5b9ULL);
                    }
                }
                if (file.bad() || file_bytes == 0)
                    return std::nullopt;
                total_bytes += file_bytes;
                // Mix a separator so [A, B] differs from [AB].
                h1 = (h1 ^ 0xFFULL) * 1099511628211ULL;
                h2 = ((h2 << 13) | (h2 >> 51)) ^ (file_bytes * 0x94d049bb133111ebULL);
            }
            if (total_bytes == 0)
                return std::nullopt;
            return std::array{h1, h2, total_bytes};
        }
    } // namespace

    void Trainer::update_mask_area(ParentCharts& group, const core::param::OptimizationParameters& opt, MaskFile ahead) {
        using namespace core;
        using param::MaskMode;
        if (opt.mask_mode == MaskMode::None || opt.mask_mode == MaskMode::AlphaConsistent) {
            group.retained_scale = 1;
            group.active_faces = 0x3f;
            group.mode = opt.mask_mode;
            return;
        }
        const bool bands = mask_sampling_for(opt.mask_mode) == MaskSampling::ThreeClass;
        const bool invert_masks = training_inverts_masks(opt.mask_mode, opt.invert_masks);
        std::vector<uint64_t> revisions;
        revisions.reserve(group.cameras.size());
        for (auto* view : group.cameras)
            revisions.push_back(view->mask_revision());
        if (group.mask_revisions == revisions && group.mode == opt.mask_mode && group.threshold == opt.mask_threshold &&
            group.invert == invert_masks && group.use_alpha == opt.use_alpha_as_mask)
            return;

        // Hash a shared file-backed source mask so identical static camera masks
        // across thousands of photographs reuse one parent-domain integral without
        // decoding per photograph or allocating per-camera streams.
        using MaskAreaKey = std::tuple<int, uint64_t, uint64_t, uint64_t, int, uint32_t, bool, bool>;
        std::optional<MaskAreaKey> cache_key;
        if (group.lens_group_id >= 0) {
            if (!ahead.digest)
                ahead.digest = shared_mask_digest(group.cameras);
            if (ahead.digest) {
                const auto [h1, h2, total_bytes] = *ahead.digest;
                uint32_t threshold_bits = 0;
                std::memcpy(&threshold_bits, &opt.mask_threshold, sizeof(threshold_bits));
                cache_key.emplace(group.lens_group_id, h1, h2, total_bytes, static_cast<int>(opt.mask_mode),
                                  threshold_bits, invert_masks, opt.use_alpha_as_mask);
                if (const auto found = parent_mask_area_cache_.find(*cache_key);
                    found != parent_mask_area_cache_.end()) {
                    std::tie(group.retained_scale, group.active_faces) = found->second;
                    group.mode = opt.mask_mode;
                    group.threshold = opt.mask_threshold;
                    group.invert = invert_masks;
                    group.use_alpha = opt.use_alpha_as_mask;
                    group.mask_revisions = std::move(revisions);
                    return;
                }
            }
        }

        // Integrate the mask once over all siblings on the active queue
        // (never touching per-camera lazy streams), before any random tile,
        // structure gain, residual-dependent clipping or crop attenuation.
        const auto& lens_ops = *training_op_extensions(default_gpu_backend()).lens;
        const float final_threshold =
            opt.mask_threshold > 0.0f && opt.mask_threshold <= 1.0f ? opt.mask_threshold : 0.5f;
        std::vector<Tensor> masses;
        Tensor source_file_mask;
        std::vector<std::filesystem::path> loaded_mask_paths;
        Tensor alpha;
        const auto on_active_queue = [](Tensor image) {
            const auto queue = TensorExecutionTarget::current();
            if (image.device() != Device::GPU)
                return image.to(Device::GPU, queue);
            image.sync_to_stream(queue);
            image.set_stream(queue);
            return image;
        };
        const auto load_mask_source_2d = [&](const std::filesystem::path& path, Tensor* predecoded) -> Tensor {
            const ImageLoadParams load_params{
                .path = path,
                .resize_factor = 1,
                .max_width = 0,
                .mask_grayscale = true};
            Tensor loaded = (predecoded && predecoded->is_valid())
                                ? std::exchange(*predecoded, Tensor{})
                                : load_image_cached(load_params);
            loaded = on_active_queue(std::move(loaded));
            if (loaded.ndim() == 3 && loaded.shape()[0] >= 3) {
                const auto r = loaded.slice(0, 0, 1).squeeze(0);
                const auto g = loaded.slice(0, 1, 2).squeeze(0);
                const auto b = loaded.slice(0, 2, 3).squeeze(0);
                loaded = (r + g + b) / 3.0f;
            } else if (loaded.ndim() == 3 && loaded.shape()[0] == 1) {
                loaded = loaded.squeeze(0);
            }
            if (loaded.dtype() == DataType::UInt8)
                loaded = normalize_mask_bytes(loaded);
            else if (loaded.dtype() != DataType::Float32)
                loaded = loaded.to(DataType::Float32);
            return loaded;
        };
        const auto combine_mask_2d = [&](Tensor base, Tensor extra) -> Tensor {
            if (extra.shape()[0] != base.shape()[0] || extra.shape()[1] != base.shape()[1]) {
                extra = resize_mask(extra, base.shape()[0], base.shape()[1], mask_sampling_for(opt.mask_mode));
            }
            return invert_masks ? base.maximum(extra) : base.minimum(extra);
        };
        for (size_t j = 0; j < group.lenses.size(); ++j) {
            const auto& lens = group.lenses[j];
            auto& view = *group.cameras[j];
            Tensor mask;
            if (view.has_in_memory_mask()) {
                Tensor src = view.raw_mask_tensor();
                if (src.is_valid()) {
                    src = on_active_queue(std::move(src));
                    if (src.dtype() == DataType::UInt8)
                        src = normalize_mask_bytes(src);
                    else if (src.dtype() != DataType::Float32)
                        src = src.to(DataType::Float32);
                    if (src.ndim() == 3 && src.shape()[0] == 1)
                        src = src.squeeze(0);
                    else if (src.ndim() == 3 && src.shape()[2] == 1)
                        src = src.squeeze(2);
                    for (const auto& extra_path : view.extra_mask_paths()) {
                        if (extra_path.empty())
                            continue;
                        std::error_code ec;
                        if (!core::native_fs::is_regular_file(extra_path, ec) || ec) {
                            throw std::runtime_error(std::format(
                                "Camera mask file does not exist or is not a regular file: '{}'",
                                core::path_to_utf8(extra_path)));
                        }
                        src = combine_mask_2d(std::move(src), load_mask_source_2d(extra_path, nullptr));
                    }
                    if (invert_masks)
                        src = Tensor::full(src.shape(), 1.0f, src.device()) - src;
                    const auto scaled = prepare_undistort_params(
                        view.undistort_params(), static_cast<int>(src.shape()[1]), static_cast<int>(src.shape()[0]),
                        params_.dataset.resize_factor, params_.dataset.max_width);
                    mask = undistort_mask_area(src, scaled, src.stream(), mask_sampling_for(opt.mask_mode));
                    if (!bands && opt.mask_threshold > 0)
                        mask = mask.ge(final_threshold);
                }
            } else if (view.has_mask()) {
                const auto view_paths = view.all_mask_paths();
                if (!view_paths.empty()) {
                    if (!source_file_mask.is_valid() || loaded_mask_paths != view_paths) {
                        const auto first_paths = group.cameras.front()->all_mask_paths();
                        const bool use_ahead = ahead.decoded.is_valid() && view_paths.size() == 1 &&
                                               first_paths.size() == 1 &&
                                               view_paths.front() == first_paths.front();
                        Tensor combined = load_mask_source_2d(view_paths.front(), use_ahead ? &ahead.decoded : nullptr);
                        for (size_t k = 1; k < view_paths.size(); ++k) {
                            combined = combine_mask_2d(std::move(combined), load_mask_source_2d(view_paths[k], nullptr));
                        }
                        source_file_mask = std::move(combined);
                        loaded_mask_paths = view_paths;
                    }
                    const auto scaled = prepare_undistort_params(
                        view.undistort_params(), static_cast<int>(source_file_mask.shape()[1]),
                        static_cast<int>(source_file_mask.shape()[0]),
                        params_.dataset.resize_factor, params_.dataset.max_width);
                    mask = undistort_mask_area(source_file_mask, scaled, source_file_mask.stream(),
                                               mask_sampling_for(opt.mask_mode));
                    quantize_mask_to_byte_grid(mask);
                    if (invert_masks)
                        mask = Tensor::full(mask.shape(), 1.0f, mask.device()) - mask;
                    if (!bands && opt.mask_threshold > 0)
                        mask = mask.ge(final_threshold);
                }
            } else if (opt.use_alpha_as_mask && view.has_alpha()) {
                if (!alpha.is_valid())
                    alpha = on_active_queue(
                        io::load_rgba_image_cpu_decoded(view.image_path(), 1, 0, nullptr,
                                                        params_.dataset.loading_params.use_16bit_color, true)
                            .slice(0, 3, 4)
                            .squeeze(0)
                            .contiguous());
                const auto scaled = prepare_undistort_params(view.undistort_params(), alpha.shape()[1], alpha.shape()[0],
                                                             params_.dataset.resize_factor, params_.dataset.max_width);
                mask = undistort_mask_area(alpha, scaled, alpha.stream(), mask_sampling_for(opt.mask_mode));
                if (invert_masks)
                    mask = mask * (-1.f) + 1.f;
                if (!bands && opt.mask_threshold > 0)
                    mask = mask.ge(opt.mask_threshold);
            }
            auto measure = lens_ops.face_weights(group.lenses, static_cast<int>(j), 0, 0, 0, lens.dst_width,
                                                 lens.dst_height)
                               .measure;
            if (mask.is_valid()) {
                if (bands)
                    mask = mask.gt(kernels::kMaskKeepMin);
                measure.mul_(mask.to(DataType::Float32));
            }
            masses.push_back(measure.sum());
        }
        // One readback for all faces. Segment bands and alpha targets supervise a face without kept pixels, so only
        // Ignore masks retire one.
        float total = 0;
        std::uint8_t active = 0;
        const auto mass = Tensor::stack(masses).cpu().to_vector();
        for (size_t j = 0; j < mass.size(); ++j) {
            total += mass[j];
            if (mass[j] > 0)
                active |= static_cast<std::uint8_t>(1u << j);
        }
        group.retained_scale = retained_scale(group.domain_area, total);
        group.active_faces = opt.mask_mode == MaskMode::Ignore ? active : 0x3f;
        if (cache_key)
            parent_mask_area_cache_.emplace(*cache_key, std::pair{group.retained_scale, group.active_faces});
        group.mode = opt.mask_mode;
        group.threshold = opt.mask_threshold;
        group.invert = invert_masks;
        group.use_alpha = opt.use_alpha_as_mask;
        group.mask_revisions = std::move(revisions);
    }

    std::vector<size_t> Trainer::drawn_training_views() {
        // An Ignore mask can leave a face of a photograph without a kept pixel. Never draw such faces, unless that
        // would leave nothing to draw; the drawn faces of a photograph then stand for all of it. Only mask files
        // count: an in-memory mask can change during training, and alpha would need every RGBA image decoded.
        const auto& opt = params_.optimization;
        for (auto& [photograph, group] : parent_charts_)
            group.drawn_faces = 0x3f;
        if (temporal_range_ || opt.mask_mode != core::param::MaskMode::Ignore || !train_dataset_)
            return {};
        std::vector<ParentCharts*> masked;
        for (auto& [photograph, group] : parent_charts_)
            if (!group.cameras.empty() && std::ranges::all_of(group.cameras, [](const auto* view) {
                    return view->has_mask() && !view->has_in_memory_mask();
                }))
                masked.push_back(&group);
        if (masked.empty())
            return {};
        // Hash the mask files on up to eight threads, then decode each distinct one at most eight ahead of the
        // integration, which stays on this thread and in order, so a repeated mask reuses the first one's result.
        const size_t workers = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 8);
        std::vector<MaskFile> files(masked.size());
        {
            std::atomic<size_t> next = 0;
            std::vector<std::future<void>> hashing;
            for (size_t t = 0; t < workers; ++t)
                hashing.push_back(std::async(std::launch::async, [&] {
                    for (size_t i = next++; i < masked.size(); i = next++)
                        if (masked[i]->lens_group_id >= 0)
                            files[i].digest = shared_mask_digest(masked[i]->cameras);
                }));
            for (auto& task : hashing)
                task.get();
        }
        std::map<std::pair<int, std::array<uint64_t, 3>>, size_t> first;
        std::vector<std::future<core::Tensor>> decoding(masked.size());
        for (size_t i = 0, issued = 0, ahead = 0; i < masked.size(); ++i) {
            for (; issued < masked.size() && ahead < workers; ++issued) {
                const auto first_paths = masked[issued]->cameras.front()->all_mask_paths();
                if (!files[issued].digest || first_paths.size() != 1 ||
                    !first.try_emplace({masked[issued]->lens_group_id, *files[issued].digest}, issued).second)
                    continue;
                ++ahead;
                decoding[issued] = std::async(std::launch::async, [path = first_paths.front()] {
                    try {
                        io::LoadParams lp{};
                        lp.resize_factor = 1;
                        lp.max_width = 0;
                        return io::load_mask_image_cpu_decoded(path, lp);
                    } catch (...) {
                        // LFS-CENSUS-OK(empty-catch): update_mask_area decodes it again and reports the failure.
                        return core::Tensor{};
                    }
                });
            }
            if (decoding[i].valid()) {
                files[i].decoded = decoding[i].get();
                --ahead;
            }
            update_mask_area(*masked[i], opt, std::move(files[i]));
            masked[i]->drawn_faces = masked[i]->active_faces;
        }
        std::vector<size_t> drawn;
        for (size_t i = 0; i < train_dataset_->size(); ++i) {
            const auto* view = train_dataset_->get_camera(i);
            const auto group = parent_charts_.find(view->photograph_uid());
            const auto face = group == parent_charts_.end()
                                  ? std::ptrdiff_t{0}
                                  : std::ranges::find(group->second.views, view->uid()) - group->second.views.begin();
            if (group == parent_charts_.end() || face == std::ssize(group->second.views) ||
                (group->second.drawn_faces >> face & 1) != 0)
                drawn.push_back(i);
        }
        if (drawn.empty() || drawn.size() == train_dataset_->size()) {
            for (auto& [photograph, group] : parent_charts_)
                group.drawn_faces = 0x3f;
            return {};
        }
        LOG_INFO("Never drawing {} split views without kept mask pixels", train_dataset_->size() - drawn.size());
        return drawn;
    }

    lfs::Result<int> Trainer::camera_slot_count() const {
        // Training and checkpoint state use the original camera UID as the slot.
        // Disabled, missing-image and evaluation cameras must not shrink that space.
        int camera_slots = 0;
        auto cameras = scene_->getAllCameras();
        for (const auto& dataset : {train_dataset_, val_dataset_}) {
            if (dataset)
                cameras.insert(cameras.end(), dataset->get_cameras().begin(), dataset->get_cameras().end());
        }
        for (const auto& camera : cameras) {
            const int uid = camera->photograph_uid();
            if (uid < 0 || uid == std::numeric_limits<int>::max()) {
                return lfs::make_error({.code = lfs::ErrorCode::BoundsViolation,
                                        .domain = lfs::ErrorDomain::Training,
                                        .user_message = std::format("Invalid camera UID {} for bilateral grid", uid),
                                        .detection = LFS_SOURCE_SITE_CURRENT()});
            }
            camera_slots = std::max(camera_slots, uid + 1);
        }
        return camera_slots;
    }

    lfs::Status Trainer::initialize_calibration_correction() {
        auto slots = camera_slot_count();
        if (!slots)
            return lfs::Status::failure(std::move(slots).error());
        calibration_correction_ = std::make_unique<CalibrationCorrection>(*slots);
        return {};
    }

    void Trainer::adopt_legacy_view_uids() {
        if (!train_dataset_)
            return;
        const auto legacy = [&](const int uid) {
            const auto it = legacy_view_uids_.find(uid);
            return it == legacy_view_uids_.end() ? uid : it->second;
        };
        // Face-local slices cannot be interpreted as fields in sensor coordinates.
        // Earlier layouts reserved additional slots beyond all scene photographs.
        if (bilateral_grid_) {
            const auto slots = camera_slot_count();
            if (slots && bilateral_grid_->num_images() != *slots && has_multiview_undistort_views()) {
                LOG_WARN("Restarting the checkpoint's face-local bilateral grid in photograph coordinates");
                bilateral_grid_.reset();
                if (auto init = initialize_bilateral_grid(); !init)
                    LOG_WARN("Failed to restart the bilateral grid: {}", init.error());
            }
        }
        // PPISP numbers its frames in training order, which the ids do not change: renaming the frames maps them.
        if (ppisp_) {
            const auto& cameras = train_dataset_->get_cameras();
            const bool known_photos = std::ranges::all_of(
                cameras, [&](const auto& camera) { return ppisp_->is_known_frame(camera->photograph_uid()); });
            if (!known_photos) {
                const auto known = [&](const auto& id) {
                    return std::ranges::all_of(
                        cameras, [&](const auto& camera) { return ppisp_->is_known_frame(id(camera->uid())); });
                };
                // Earlier ids show as a frame beyond every id of this run, or as training views that are only known by
                // their earlier ids.
                int view_slots = 0;
                for (const auto& dataset : {train_dataset_, val_dataset_})
                    if (dataset)
                        for (const auto& view : dataset->get_cameras())
                            view_slots = std::max(view_slots, view->uid() + 1);
                const bool beyond = std::ranges::any_of(legacy_view_uids_, [&](const auto& ids) {
                    return ids.second >= view_slots && ppisp_->is_known_frame(ids.second);
                });
                if (beyond || (!known(std::identity{}) && known(legacy))) {
                    // Every view of the run is renamed, the held-out ones too: left alone, their earlier ids are the
                    // ids other views have now.
                    std::unordered_map<int, int> renamed;
                    for (const auto& [uid, earlier] : legacy_view_uids_)
                        renamed.emplace(earlier, uid);
                    if (ppisp_->rename_frames(renamed)) {
                        LOG_INFO("PPISP: mapped {} pinhole views from the ids of an earlier version", renamed.size());
                    } else {
                        LOG_WARN("The checkpoint's PPISP frames cannot be mapped to the pinhole views; restarting PPISP");
                        ppisp_.reset();
                        if (auto init = initialize_ppisp(); !init)
                            LOG_WARN("Failed to restart PPISP: {}", init.error());
                    }
                }
            }
        }
    }

    std::expected<void, std::string> Trainer::initialize_bilateral_grid() {
        if (!params_.optimization.bilateral_grid_active()) {
            return {};
        }

        try {
            BilateralGrid::Config config;
            config.lr = params_.optimization.bilateral_grid_lr;
            config.warmup_steps = lfs::core::param::SchedulePolicy(params_.optimization).bilateral_grid_warmup;

            const auto parameterization = params_.optimization.use_exposure_correction
                                              ? BilateralGridParameterization::ExposureChroma
                                              : BilateralGridParameterization::Affine;
            int schedule_iters = get_total_iterations();
            if (params_.optimization.use_exposure_correction) {
                schedule_iters = std::max(
                    1, get_total_iterations() - params_.optimization.exposure_correction_grid_start_iter);
            }

            auto slots = camera_slot_count();
            if (!slots)
                return std::unexpected(std::string(slots.error().user_message()));
            const int camera_slots = *slots;
            bilateral_grid_ = std::make_unique<BilateralGrid>(
                camera_slots,
                params_.optimization.bilateral_grid_X,
                params_.optimization.bilateral_grid_Y,
                params_.optimization.bilateral_grid_W,
                schedule_iters,
                config,
                parameterization);

            LOG_INFO("Bilateral grid initialized: {}x{}x{} for {} camera slots ({} train images)",
                     params_.optimization.bilateral_grid_X,
                     params_.optimization.bilateral_grid_Y,
                     params_.optimization.bilateral_grid_W,
                     camera_slots,
                     train_dataset_size_);

            return {};
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Failed to init bilateral grid: {}", e.what()));
        }
    }

    void Trainer::configure_ppisp_vignetting(const lfs::core::param::TrainingParameters* override_params) {
        if (!ppisp_) {
            return;
        }
        const auto& opt = override_params ? override_params->optimization : params_.optimization;
        ppisp_->set_train_vignetting(true);
        ppisp_->set_vignetting_bounds(
            PPISP::kVignettingBoundR2, PPISP::kVignettingMinFalloff,
            /*radius_weighted_reg=*/false, /*include_center_offset=*/false);
        const bool exposure_correction = opt.use_exposure_correction;
        const bool lidar_exposure = exposure_correction && opt.use_lidar_priors;
        const bool has_multiview_undistort = has_multiview_undistort_views();
        const bool shared_photos = lidar_exposure || has_multiview_undistort;
        const bool independent_intrinsics =
            exposure_correction &&
            opt.bg_mode == lfs::core::param::BackgroundMode::Skysphere &&
            !shared_photos &&
            ppisp_->num_cameras() == ppisp_->num_frames();
        if (has_multiview_undistort || independent_intrinsics) {
            // Multi-view undistortion splits each wide-FOV lens into off-axis pinhole cube faces,
            // and per-image calibrations lack repeated camera measurements for radial vignetting.
            ppisp_->set_train_vignetting(false);
            return;
        }
        if (opt.undistort || !train_dataset_) {
            return;
        }
        bool any_camera = false;
        bool all_native_fisheye = true;
        const auto mask_aperture_policy =
            fisheye_mask_aperture_policy(opt.mask_mode, opt.invert_masks, opt.mask_threshold);

        std::vector<const lfs::core::Camera*> train_cams;
        train_cams.reserve(train_dataset_->get_cameras().size());
        for (const auto& cam : train_dataset_->get_cameras()) {
            if (cam)
                train_cams.push_back(cam.get());
        }
        std::vector<const lfs::core::Camera*> val_cams;
        if (val_dataset_) {
            val_cams.reserve(val_dataset_->get_cameras().size());
            for (const auto& cam : val_dataset_->get_cameras()) {
                if (cam)
                    val_cams.push_back(cam.get());
            }
        }

        const auto check_native_fisheye = [&](const std::vector<const lfs::core::Camera*>& list) {
            for (const auto* cam : list) {
                any_camera = true;
                const auto m = cam->camera_model_type();
                const bool is_native_fisheye =
                    !cam->is_undistort_prepared() &&
                    (m == lfs::core::CameraModelType::FISHEYE ||
                     m == lfs::core::CameraModelType::THIN_PRISM_FISHEYE);
                if (!is_native_fisheye) {
                    all_native_fisheye = false;
                    return;
                }
            }
        };
        check_native_fisheye(train_cams);
        if (all_native_fisheye)
            check_native_fisheye(val_cams);
        if (!any_camera || !all_native_fisheye) {
            return;
        }

        const int train_resize_factor =
            override_params ? override_params->dataset.resize_factor : train_dataset_->get_resize_factor();
        const int train_max_width =
            override_params ? override_params->dataset.max_width : train_dataset_->get_max_width();
        float max_bound_r2 = compute_fisheye_aperture_bound_r2(
            train_cams, mask_aperture_policy, train_resize_factor, train_max_width);
        if (!val_cams.empty()) {
            const int val_resize_factor =
                override_params ? override_params->dataset.resize_factor : val_dataset_->get_resize_factor();
            const int val_max_width =
                override_params ? override_params->dataset.max_width : val_dataset_->get_max_width();
            max_bound_r2 = std::max(
                max_bound_r2,
                compute_fisheye_aperture_bound_r2(val_cams, mask_aperture_policy, val_resize_factor, val_max_width));
        }
        // Bound vignetting at the true active aperture radius (measured from active masks at the
        // resolved training dimensions or conservative rectangular corners) with radius-weighted
        // regularization and per-channel center-offset enforcement so active corners never darken
        // below min_falloff.
        ppisp_->set_vignetting_bounds(
            max_bound_r2, 0.50f, /*radius_weighted_reg=*/true, /*include_center_offset=*/true);
    }

    std::expected<void, std::string> Trainer::initialize_ppisp() {
        if (!params_.optimization.ppisp_active()) {
            return {};
        }

        try {
            const bool exposure_correction = params_.optimization.use_exposure_correction;
            const bool lidar_exposure = exposure_correction && params_.optimization.use_lidar_priors;
            // The pinhole views of one photograph share its exposure and colour.
            const bool has_multiview_undistort = has_multiview_undistort_views();
            const bool shared_photos = lidar_exposure || has_multiview_undistort;

            std::vector<std::pair<int, int>> unique_frames;
            std::unordered_set<int> seen_frame_uids;
            for (const auto& cam : train_dataset_->get_cameras()) {
                if (!cam) {
                    continue;
                }
                const int fuid = shared_photos ? cam->photograph_uid() : cam->uid();
                if (seen_frame_uids.insert(fuid).second) {
                    unique_frames.emplace_back(fuid, cam->camera_id());
                }
            }

            // A calibration per image provides no repeated measurements from
            // which to distinguish radial lens falloff from scene illumination.
            std::unordered_set<int> camera_ids;
            for (const auto& [uid, id] : unique_frames)
                camera_ids.insert(id);
            const bool independent_intrinsics =
                exposure_correction && params_.optimization.bg_mode == lfs::core::param::BackgroundMode::Skysphere &&
                !shared_photos && camera_ids.size() == unique_frames.size();
            PPISPConfig config;
            config.lr = params_.optimization.ppisp_lr;
            config.warmup_steps = lfs::core::param::SchedulePolicy(params_.optimization).ppisp_warmup;
            if (exposure_correction) {
                if ((lidar_exposure || params_.optimization.bg_mode == lfs::core::param::BackgroundMode::Skysphere) &&
                    config.warmup_steps == lfs::core::param::OptimizationParameters{}.ppisp_warmup_steps) {
                    config.warmup_steps = std::min(config.warmup_steps, 100);
                }
                // All faces update one exposure. Advance the optimizer clock
                // on observations of the photograph, including split views.
                if (lidar_exposure || independent_intrinsics ||
                    (has_multiview_undistort && params_.optimization.bg_mode == lfs::core::param::BackgroundMode::Skysphere)) {
                    config.final_lr_factor = 0.10;
                    config.sparse_frame_adam = true;
                    config.exposure_lr_scale = std::clamp(static_cast<double>(unique_frames.size()) / 25.0, 2.0, 40.0);
                    config.color_lr_scale = std::clamp(static_cast<double>(unique_frames.size()) / 150.0, 1.0, 6.0);
                }
                config.train_crf = false;
                config.exposure_mean = 0.0f;
                config.color_mean = 0.0f;
                config.crf_channel = 0.0f;
                config.vig_center = 0.02f;
                config.vig_non_pos = 0.01f;
                config.vig_channel = 0.1f;
            } else {
                const float reg_weight = params_.optimization.ppisp_reg_weight;
                config.exposure_mean *= reg_weight;
                config.vig_center *= reg_weight;
                config.vig_channel *= reg_weight;
                config.vig_non_pos *= reg_weight;
                config.color_mean *= reg_weight;
                config.crf_channel *= reg_weight;
            }

            ppisp_ = std::make_unique<PPISP>(get_total_iterations(), config);
            for (const auto& [fuid, cam_id] : unique_frames) {
                ppisp_->register_frame(fuid, cam_id);
            }
            ppisp_->finalize();
            configure_ppisp_vignetting();

            LOG_INFO("PPISP initialized: {} cameras (physical), {} frames (shared_photos={}), lr={:.2e}, warmup={}, "
                     "sparse_adam={}, exp_lr_scale={:.1f}, color_lr_scale={:.1f}, train_crf={}, train_vignetting={} "
                     "(from step {}, falloff >= {:.2f} at r^2={:.2f})",
                     ppisp_->num_cameras(), ppisp_->num_frames(), shared_photos,
                     params_.optimization.ppisp_lr, config.warmup_steps, config.sparse_frame_adam,
                     config.exposure_lr_scale, config.color_lr_scale, config.train_crf, ppisp_->train_vignetting(),
                     ppisp_->vignetting_start_step(), ppisp_->vignetting_min_falloff(), ppisp_->vignetting_bound_r2());

            const bool resume = params_.resume_checkpoint.has_value() || params_.resume_project.has_value();
            if (params_.optimization.ppisp_exposure_from_exif && !resume) {
                std::vector<int> uids;
                std::vector<std::filesystem::path> paths;
                std::unordered_set<int> seen_exif_uids;
                for (const auto& cam : train_dataset_->get_cameras()) {
                    if (!cam) {
                        continue;
                    }
                    const int fuid = ppisp_frame_uid(*cam);
                    if (ppisp_->is_known_frame(fuid) && seen_exif_uids.insert(fuid).second) {
                        uids.push_back(fuid);
                        paths.push_back(cam->image_path());
                    }
                }
                const auto evs = lfs::core::exif_exposure_ev_for_training_images(paths, params_.dataset.data_path);
                std::vector<std::pair<int, float>> uid_ev;
                for (size_t i = 0; i < evs.size(); ++i) {
                    if (evs[i]) {
                        uid_ev.emplace_back(uids[i], static_cast<float>(*evs[i]));
                    }
                }
                const int n = static_cast<int>(uid_ev.size());
                const int m = ppisp_->num_frames();
                if (n == 0) {
                    LOG_DEBUG("PPISP exposure EXIF seed skipped: no tags in {} frames", m);
                } else {
                    double sum = 0.0;
                    for (const auto& item : uid_ev) {
                        sum += static_cast<double>(item.second);
                    }
                    const double mean = sum / static_cast<double>(n);
                    ppisp_exif_exposure_mean_ = static_cast<float>(mean);
                    ppisp_->set_exif_exposure_mean(ppisp_exif_exposure_mean_);
                    ppisp_->seed_exposure(uid_ev);
                    LOG_INFO("PPISP exposure seeded from EXIF for {} of {} frames (mean {:.2f} EV)",
                             n, m, mean);
                }
            }

            if (auto result = apply_ppisp_sidecar_if_configured(); !result) {
                return result;
            }

            return {};
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Failed to init PPISP: {}", e.what()));
        }
    }

    std::expected<Trainer::PPISPSidecarMappings, std::string> Trainer::build_ppisp_sidecar_mappings(
        const PPISP& loaded_ppisp,
        const PPISPFileMetadata& metadata,
        const std::filesystem::path& sidecar_path) const {

        if (!ppisp_ || !ppisp_->isFinalized()) {
            return std::unexpected("Cannot apply PPISP sidecar before PPISP initialization is complete");
        }
        if (!train_dataset_) {
            return std::unexpected("Cannot apply PPISP sidecar without an active training dataset");
        }
        if (metadata.empty()) {
            return std::unexpected(std::format(
                "Frozen PPISP sidecar '{}' has no dataset metadata. Older sidecars cannot be verified against the current dataset; resave the source model with sidecar metadata first.",
                lfs::core::path_to_utf8(sidecar_path)));
        }
        if (static_cast<int>(metadata.frame_image_names.size()) != loaded_ppisp.num_frames() ||
            static_cast<int>(metadata.frame_camera_ids.size()) != loaded_ppisp.num_frames()) {
            return std::unexpected(std::format(
                "PPISP sidecar metadata frame count mismatch: metadata has {} names / {} camera ids but sidecar has {} frames",
                metadata.frame_image_names.size(),
                metadata.frame_camera_ids.size(),
                loaded_ppisp.num_frames()));
        }
        if (static_cast<int>(metadata.camera_ids.size()) != loaded_ppisp.num_cameras()) {
            return std::unexpected(std::format(
                "PPISP sidecar metadata camera count mismatch: metadata has {} camera ids but sidecar has {} cameras",
                metadata.camera_ids.size(),
                loaded_ppisp.num_cameras()));
        }

        const auto current_dataset_path = lfs::core::path_to_utf8(params_.dataset.data_path);
        if (!metadata.dataset_path_utf8.empty() && metadata.dataset_path_utf8 != current_dataset_path) {
            LOG_INFO("Frozen PPISP sidecar dataset path differs from current dataset path: '{}' vs '{}'",
                     metadata.dataset_path_utf8, current_dataset_path);
        }
        if (!metadata.images_folder.empty() && metadata.images_folder != params_.dataset.images) {
            LOG_INFO("Frozen PPISP sidecar images folder differs from current training config: '{}' vs '{}'",
                     metadata.images_folder, params_.dataset.images);
        }

        auto make_frame_key = [](std::string_view image_name, int camera_id) {
            return std::format("{}\n{}", image_name, camera_id);
        };

        std::unordered_map<std::string, int> source_frame_index_by_key;
        source_frame_index_by_key.reserve(metadata.frame_image_names.size());
        for (size_t i = 0; i < metadata.frame_image_names.size(); ++i) {
            auto [_, inserted] = source_frame_index_by_key.emplace(
                make_frame_key(metadata.frame_image_names[i], metadata.frame_camera_ids[i]),
                static_cast<int>(i));
            if (!inserted) {
                return std::unexpected(std::format(
                    "PPISP sidecar metadata contains duplicate frame key for image '{}' and camera {}",
                    metadata.frame_image_names[i],
                    metadata.frame_camera_ids[i]));
            }
        }

        PPISPSidecarMappings mappings;
        mappings.frame_mapping.reserve(static_cast<size_t>(ppisp_->num_frames()));
        std::unordered_set<int> seen_target_uids;
        seen_target_uids.reserve(static_cast<size_t>(ppisp_->num_frames()));
        std::unordered_set<std::string> seen_target_frames;
        seen_target_frames.reserve(static_cast<size_t>(ppisp_->num_frames()));
        for (const auto& cam : train_dataset_->get_cameras()) {
            if (!cam) {
                continue;
            }
            const int fuid = ppisp_frame_uid(*cam);
            if (!seen_target_uids.insert(fuid).second) {
                continue;
            }
            const bool shared_photo = (fuid != cam->uid()) &&
                                      cam->is_undistort_prepared() &&
                                      lfs::core::is_view(cam->undistort_params());
            const std::string frame_name =
                shared_photo ? lfs::core::photograph_image_name(cam->image_name()) : cam->image_name();
            const auto key = make_frame_key(frame_name, cam->camera_id());
            if (!seen_target_frames.insert(key).second) {
                return std::unexpected(std::format(
                    "Current training dataset contains duplicate frame key for image '{}' and camera {}",
                    frame_name,
                    cam->camera_id()));
            }
            const auto it = source_frame_index_by_key.find(key);
            if (it == source_frame_index_by_key.end()) {
                return std::unexpected(std::format(
                    "Frozen PPISP sidecar is missing frame '{}' for camera {}",
                    frame_name,
                    cam->camera_id()));
            }
            mappings.frame_mapping.push_back(it->second);
        }
        if (seen_target_frames.size() != source_frame_index_by_key.size()) {
            return std::unexpected(std::format(
                "Frozen PPISP sidecar dataset mismatch: sidecar has {} frame keys but current training dataset has {}",
                source_frame_index_by_key.size(),
                seen_target_frames.size()));
        }

        std::unordered_map<int, int> source_camera_index_by_id;
        source_camera_index_by_id.reserve(metadata.camera_ids.size());
        for (size_t i = 0; i < metadata.camera_ids.size(); ++i) {
            auto [_, inserted] = source_camera_index_by_id.emplace(metadata.camera_ids[i], static_cast<int>(i));
            if (!inserted) {
                return std::unexpected(std::format(
                    "PPISP sidecar metadata contains duplicate camera id {}",
                    metadata.camera_ids[i]));
            }
        }

        const auto target_camera_ids = ppisp_->ordered_camera_ids();
        mappings.camera_mapping.reserve(target_camera_ids.size());
        for (const int camera_id : target_camera_ids) {
            const auto it = source_camera_index_by_id.find(camera_id);
            if (it == source_camera_index_by_id.end()) {
                return std::unexpected(std::format(
                    "Frozen PPISP sidecar is missing camera id {} required by the current dataset",
                    camera_id));
            }
            mappings.camera_mapping.push_back(it->second);
        }
        if (target_camera_ids.size() != source_camera_index_by_id.size()) {
            return std::unexpected(std::format(
                "Frozen PPISP sidecar dataset mismatch: sidecar has {} camera ids but current training dataset uses {}",
                source_camera_index_by_id.size(),
                target_camera_ids.size()));
        }

        return mappings;
    }

    std::expected<void, std::string> Trainer::apply_ppisp_sidecar_if_configured() {
        if (!should_apply_ppisp_sidecar_on_init()) {
            return {};
        }
        if (!ppisp_ || !ppisp_->isFinalized()) {
            return std::unexpected("Cannot apply PPISP sidecar before PPISP initialization is complete");
        }

        PPISP loaded_ppisp(1);
        PPISPFileMetadata metadata;
        const auto sidecar_path = params_.optimization.ppisp_sidecar_path;

        if (auto result = load_ppisp_file(sidecar_path, loaded_ppisp, nullptr, &metadata); !result) {
            return std::unexpected(std::format(
                "Failed to load frozen PPISP sidecar '{}': {}",
                lfs::core::path_to_utf8(sidecar_path),
                result.error()));
        }

        auto mappings_result = build_ppisp_sidecar_mappings(loaded_ppisp, metadata, sidecar_path);
        if (!mappings_result) {
            return std::unexpected(mappings_result.error());
        }
        auto& mappings = *mappings_result;

        if (static_cast<int>(mappings.frame_mapping.size()) != ppisp_->num_frames()) {
            return std::unexpected(std::format(
                "Frozen PPISP sidecar frame mapping size mismatch: {} mappings for {} target frames",
                mappings.frame_mapping.size(),
                ppisp_->num_frames()));
        }
        if (static_cast<int>(mappings.camera_mapping.size()) != ppisp_->num_cameras()) {
            return std::unexpected(std::format(
                "Frozen PPISP sidecar camera mapping size mismatch: {} mappings for {} target cameras",
                mappings.camera_mapping.size(),
                ppisp_->num_cameras()));
        }

        if (auto result = ppisp_->copy_inference_weights_from(
                loaded_ppisp, mappings.frame_mapping, mappings.camera_mapping);
            !result) {
            return std::unexpected(std::format(
                "Failed to import frozen PPISP weights from '{}': {}",
                lfs::core::path_to_utf8(sidecar_path),
                result.error()));
        }

        LOG_INFO("Loaded frozen PPISP sidecar '{}' ({} cameras, {} frames{})",
                 lfs::core::path_to_utf8(sidecar_path),
                 loaded_ppisp.num_cameras(),
                 loaded_ppisp.num_frames(),
                 ", metadata-mapped");
        return {};
    }

    std::expected<void, std::string> Trainer::initialize_ppisp_controller() {
        if (!params_.optimization.ppisp_use_controller || !params_.optimization.ppisp_active()) {
            return {};
        }

        if (!ppisp_) {
            return std::unexpected("PPISP must be initialized before controller");
        }

        try {
            const lfs::core::TensorWorkQueue::Scope execution_scope(*training_queue_);
            const bool import_frozen_sidecar_controller = should_apply_ppisp_sidecar_on_init();
            const auto sidecar_path = params_.optimization.ppisp_sidecar_path;
            PPISPFileHeader sidecar_header{};
            if (import_frozen_sidecar_controller) {
                std::ifstream file;
                if (!lfs::core::open_file_for_read(sidecar_path, std::ios::binary, file)) {
                    return std::unexpected("Failed to open frozen PPISP sidecar: " +
                                           lfs::core::path_to_utf8(sidecar_path));
                }
                file.read(reinterpret_cast<char*>(&sidecar_header), sizeof(sidecar_header));
                if (!file) {
                    return std::unexpected("Failed to read frozen PPISP sidecar header: " +
                                           lfs::core::path_to_utf8(sidecar_path));
                }
                if (sidecar_header.magic != PPISP_FILE_MAGIC) {
                    return std::unexpected("Invalid frozen PPISP sidecar: wrong magic number");
                }
                if (sidecar_header.version > PPISP_FILE_VERSION) {
                    return std::unexpected("Unsupported frozen PPISP sidecar version: " +
                                           std::to_string(sidecar_header.version));
                }
                if (!has_flag(sidecar_header.flags, PPISPFileFlags::HAS_CONTROLLER)) {
                    LOG_INFO("Frozen PPISP sidecar '{}' has no controller pool; controller inference will remain disabled",
                             lfs::core::path_to_utf8(sidecar_path));
                    return {};
                }
            }

            PPISPControllerPool::Config config;
            config.lr = params_.optimization.ppisp_controller_lr;

            const int activation_step = lfs::core::param::SchedulePolicy(params_.optimization).ppisp_controller_start;
            int distillation_iters = get_total_iterations() - activation_step;
            int num_cameras = ppisp_->num_cameras();

            ppisp_controller_pool_ = std::make_unique<PPISPControllerPool>(num_cameras, distillation_iters, config);

            size_t max_h = 0, max_w = 0;
            for (const auto& cam : train_dataset_->get_cameras()) {
                if (cam) {
                    max_h = std::max(max_h, static_cast<size_t>(cam->image_height()));
                    max_w = std::max(max_w, static_cast<size_t>(cam->image_width()));
                }
            }
            ppisp_controller_pool_->allocate_buffers(max_h, max_w);

            LOG_INFO("PPISP controller pool initialized: num_cameras={}, activation_step={}, lr={:.2e}, max_image={}x{}",
                     num_cameras, activation_step,
                     params_.optimization.ppisp_controller_lr, static_cast<int>(max_h), static_cast<int>(max_w));

            if (import_frozen_sidecar_controller) {
                PPISP loaded_ppisp(1);
                auto loaded_controller = std::make_unique<PPISPControllerPool>(
                    static_cast<int>(sidecar_header.num_cameras),
                    1);
                PPISPFileMetadata metadata;
                if (auto result = load_ppisp_file(sidecar_path, loaded_ppisp, loaded_controller.get(), &metadata); !result) {
                    return std::unexpected(std::format(
                        "Failed to load frozen PPISP controller sidecar '{}': {}",
                        lfs::core::path_to_utf8(sidecar_path),
                        result.error()));
                }
                auto mappings_result = build_ppisp_sidecar_mappings(loaded_ppisp, metadata, sidecar_path);
                if (!mappings_result) {
                    return std::unexpected(mappings_result.error());
                }
                if (const auto error = ppisp_controller_pool_->copy_inference_weights_from(
                        *loaded_controller, mappings_result->camera_mapping);
                    !error.empty()) {
                    return std::unexpected(std::format(
                        "Failed to import frozen PPISP controller weights from '{}': {}",
                        lfs::core::path_to_utf8(sidecar_path),
                        error));
                }
                LOG_INFO("Loaded frozen PPISP controller from '{}' ({} cameras)",
                         lfs::core::path_to_utf8(sidecar_path),
                         loaded_controller->num_cameras());
            }

            return {};
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Failed to init PPISP controller pool: {}", e.what()));
        }
    }

    namespace {

        [[nodiscard]] lfs::gpu_ops::PhotoPath photometric_path(
            const bool masked, const bool decoupled, const float lambda) {
            if (masked) {
                return decoupled ? lfs::gpu_ops::PhotoPath::MaskedDecoupled
                                 : lfs::gpu_ops::PhotoPath::MaskedFused;
            }
            if (decoupled) {
                return lfs::gpu_ops::PhotoPath::Decoupled;
            }
            if (lambda == 0.0f) {
                return lfs::gpu_ops::PhotoPath::L1;
            }
            if (lambda == 1.0f) {
                return lfs::gpu_ops::PhotoPath::SSIM;
            }
            return lfs::gpu_ops::PhotoPath::Fused;
        }

    } // namespace

    void Trainer::prepare_evaluation_workspaces() {
        if (!training_session_ops().release_workspaces_before_evaluation)
            return;
        photo_saved_ = {};
        roi_report_photo_ = {};
        fast_saved_ = {};
        gsplat_saved_ = {};
        photo_loss_ = {};
        photo_grad_corrected_ = {};
        photo_grad_raw_ = {};
        bind_training_ops();
        // Retired storage can be reclaimed after this training queue completes.
        if (training_queue_)
            training_queue_->wait();
        core::Tensor::trim_memory_pool();
    }

    void Trainer::bind_training_ops() {
        const core::GpuBackend backend = core::default_gpu_backend();
        training_ops_ = &training_ops(backend);
        if (training_ops_->photometric != nullptr && !photo_saved_.backend) {
            photo_saved_.backend = training_ops_->photometric->create();
        }
        if (training_ops_->fast != nullptr && !fast_saved_.backend) {
            fast_saved_.backend = training_ops_->fast->create();
        }
        if (training_ops_->gsplat != nullptr && !gsplat_saved_.backend) {
            gsplat_saved_.backend = training_ops_->gsplat->create();
        }
        if (evaluator_) {
            evaluator_->set_gsplat(training_ops_->gsplat, &gsplat_saved_);
            evaluator_->set_photometric(training_ops_->photometric);
            evaluator_->set_fast(training_ops_->fast, &fast_saved_);
        }
    }

    namespace {
        // kernels::gradient_residual_loss_gradient with an optional solid-angle `measure` of the pixels, which also adds
        // an optional `extra_gradient`.
        core::Tensor residual_gradient(
            const gpu_ops::StructureOps& ops, const core::Tensor& image, const core::Tensor& target,
            const core::Tensor& pixel_weight, core::Tensor& gradient, const float weight,
            kernels::GradientResidualWorkspace& workspace, const core::Tensor& measure = {},
            const core::Tensor& extra_gradient = {}) {
            if (measure.is_valid() || extra_gradient.is_valid())
                return ops.measured_gradient_residual(image, target, pixel_weight, measure, extra_gradient, gradient,
                                                      weight, workspace);
            return kernels::gradient_residual_loss_gradient(image, target, pixel_weight, gradient, weight, workspace);
        }
    } // namespace

    void Trainer::add_gradient_residual(
        const core::Tensor& corrected, const core::Tensor& target,
        const core::Tensor& raw, const core::Tensor& pixel_weight,
        const core::param::OptimizationParameters& params, const int iteration,
        core::Tensor& loss, core::Tensor& grad_corrected, std::optional<RawGradientResidual>& raw_residual, const core::Tensor& measure) {
        if (params.gradient_loss_weight == 0.0f ||
            iteration < core::param::SchedulePolicy(params).gradient_loss_start)
            return;
        if (raw.is_valid() && raw.numel() > 0) {
            raw_residual = RawGradientResidual{.raw = raw, .target = target, .pixel_weight = pixel_weight, .measure = measure};
            return;
        }
        if (!grad_corrected.is_valid())
            grad_corrected = core::Tensor::zeros(corrected.shape(), core::Device::GPU, core::DataType::Float32);
        const auto term = residual_gradient(
            *training_ops_->structure, corrected, target, pixel_weight, grad_corrected, params.gradient_loss_weight,
            gradient_residual_workspace_, measure);
        loss = loss + term;
    }

    Trainer::StructureWeightInputs Trainer::structure_weight_inputs(
        const core::Camera& camera, const bool masked, const std::optional<float> region_weight,
        const bool require_float, const core::param::OptimizationParameters& params) const {
        return {
            .mask_revision = camera.mask_revision(),
            .calibration_revision = camera.calibration_revision(),
            .undistorted = camera.is_undistort_prepared(),
            .masked = masked,
            .mask_mode = params.mask_mode,
            .use_alpha_as_mask = masked && params.use_alpha_as_mask,
            .mask_threshold = masked ? params.mask_threshold : 0.0f,
            .invert_masks = masked && params.invert_masks,
            .require_float = require_float,
            .region_weight = region_weight,
            .cropbox = region_weight ? cropbox_ : std::nullopt,
        };
    }

    // The training image terms over the crop box region only, for the reported loss. The pixel
    // weights follow compute_photometric_loss_with_mask with the region in place of the ROI weights:
    // user masks, thin-structure emphasis, decoupled appearance SSIM and the gradient residual.
    // It evaluates the loss on its own state, so the training loss workspace and gradients stay as
    // they are; a backend that cannot leave out the gradients has them discarded. roi_report_region_sum_ keeps the
    // region's pixel weight, below one when the view misses the box.
    core::Tensor Trainer::report_region_image_loss(
        const core::Tensor& corrected, const core::Tensor& raw, const core::Tensor& target,
        const core::Tensor& mask, const core::Tensor& region, const core::Tensor& structure_map,
        const core::param::OptimizationParameters& params, const int iteration,
        const core::Tensor& mask_regularization_loss, const core::Camera* const structure_camera) {
        using core::param::MaskMode;
        if (training_ops_ == nullptr || training_ops_->photometric == nullptr)
            throw std::runtime_error(unavailable_training_family(core::default_gpu_backend(), Family::Photometric)
                                         .value_or("Photometric training ops are unavailable"));
        const auto& photometric = *training_ops_->photometric;
        const auto mode = params.mask_mode;
        const bool user_masks_photometric =
            mask.is_valid() && mask.numel() > 0 &&
            (mode == MaskMode::Segment || mode == MaskMode::Ignore || mode == MaskMode::SegmentAndIgnore);
        const core::Tensor base_weight = losses::fuse_photometric_mask_weight(
            roi_report_mask_, user_masks_photometric ? (mask.ndim() == 3 ? mask.squeeze(0) : mask) : core::Tensor{},
            region, mode == MaskMode::SegmentAndIgnore);
        core::Tensor weight = base_weight;
        float denominator = 0.0f;
        if (structure_map.is_valid()) {
            kernels::structure_photometric_weight(structure_map, base_weight, roi_report_structure_weight_,
                                                  params.thin_structure_weight, false);
            weight = roi_report_structure_weight_;
            const int height = static_cast<int>(target.shape()[1]);
            const int width = static_cast<int>(target.shape()[2]);
            denominator = structure_camera != nullptr
                              ? report_structure_denominators_.get(
                                    structure_camera->uid(),
                                    structure_weight_inputs(*structure_camera, user_masks_photometric,
                                                            region.is_valid() ? std::optional<float>(0.0f) : std::nullopt,
                                                            false, params),
                                    base_weight, height, width, params.lambda_dssim > 0.0f)
                              : kernels::structure_base_denominator(base_weight, height, width,
                                                                    params.lambda_dssim > 0.0f);
        }
        const bool decoupled = raw.is_valid() && raw.numel() > 0 && params.lambda_dssim > 0.0f;
        const lfs::gpu_ops::PhotoParams photo_params{
            .path = photometric_path(true, decoupled, params.lambda_dssim),
            .ssim_weight = params.lambda_dssim,
            .valid_padding = true,
            .denominator = denominator,
            .maps = lfs::gpu_ops::PhotoMaps::None,
        };
        if (!roi_report_photo_.backend)
            roi_report_photo_.backend = photometric.create();
        const core::Tensor raw_render = decoupled ? raw : core::Tensor{};
        core::Tensor loss;
        if (photometric.masked_value != nullptr) {
            photometric.masked_value(roi_report_photo_, corrected, raw_render, target, weight, photo_params, loss);
        } else {
            core::Tensor grad_corrected, grad_raw;
            photometric.evaluate(roi_report_photo_, corrected, raw_render, target, weight, photo_params, loss,
                                 grad_corrected, grad_raw);
            if (decoupled && photometric.add_raw_gradient != nullptr) {
                core::Tensor release; // Empty: drops the held raw-render gradient.
                photometric.add_raw_gradient(roi_report_photo_, release);
            }
        }
        // The next report rebinds these workspace views.
        loss = loss.clone();
        roi_report_region_sum_ = base_weight.sum().reshape({1});
        if (params.gradient_loss_weight > 0.0f &&
            iteration >= core::param::SchedulePolicy(params).gradient_loss_start) {
            const auto& image = raw.is_valid() && raw.numel() > 0 ? raw : corrected;
            if (!roi_report_unused_gradient_.is_valid() || roi_report_unused_gradient_.shape() != image.shape())
                roi_report_unused_gradient_ = core::Tensor::empty(image.shape(), core::Device::GPU);
            loss = loss + kernels::gradient_residual_loss_gradient(image, target, base_weight, roi_report_unused_gradient_,
                                                                   params.gradient_loss_weight, roi_report_residual_);
        }
        // Mask penalties keep their training weights, like the other regularizers. They were
        // included in the image loss being replaced, but are not part of the region's RGB loss.
        return mask_regularization_loss.is_valid() ? loss + mask_regularization_loss : loss;
    }

    void Trainer::select_blur_tolerant_ssim(const core::param::OptimizationParameters& params,
                                            const core::Tensor& gt_image, const bool in_popspa) {
        blur_sigma_ = 0.0f;
        if (in_popspa || !core::param::is_mrnf_strategy(params.strategy) || !(params.lambda_dssim > 0.0f) ||
            gt_image.ndim() < 2)
            return;
        const int height = static_cast<int>(gt_image.shape()[gt_image.ndim() - 2]);
        const int width = static_cast<int>(gt_image.shape()[gt_image.ndim() - 1]);
        blur_sigma_ = kernels::blur_tolerant_ssim_sigma(height, width);
        if (std::ranges::find(blur_sigma_logged_sizes_, std::pair{width, height}) != blur_sigma_logged_sizes_.end())
            return;
        blur_sigma_logged_sizes_.emplace_back(width, height);
        if (blur_sigma_ > 0.0f)
            LOG_INFO("MRNF blur-tolerant SSIM: {}x{} photos, blur sigma {:.4f} (radius {})", width, height, blur_sigma_,
                     static_cast<int>(std::ceil(3.0 * blur_sigma_)));
        else
            LOG_INFO("MRNF blur-tolerant SSIM: {}x{} photos, blur sigma 0 (plain SSIM below a short side of {} pixels)",
                     width, height, kernels::BLUR_TOLERANT_SSIM_MIN_SHORT_SIDE);
    }

    // Compute photometric loss AND gradient manually
    std::expected<Trainer::PhotometricLossResult, std::string> Trainer::compute_photometric_loss_with_gradient(
        const lfs::core::Tensor& corrected,
        const lfs::core::Tensor& gt_image,
        const lfs::core::param::OptimizationParameters& opt_params,
        const lfs::core::Tensor& raw_rendered, const int iteration, CalibrationCorrection* fit,
        const gpu_ops::PhotoMaps densify_map) {
        if (training_ops_ == nullptr || training_ops_->photometric == nullptr) {
            const auto reason = unavailable_training_family(
                core::default_gpu_backend(), Family::Photometric);
            return std::unexpected(reason.value_or("Photometric training ops are unavailable"));
        }
        // With SSIM the unmasked loss uses valid padding: pixels within 5 of the edge have no term of their own.
        const int photometric_valid_padding = opt_params.lambda_dssim > 0 ? 5 : 0;
        const auto photometric_value_count = [&] {
            const auto h = gt_image.shape()[1], w = gt_image.shape()[2];
            const bool padded = photometric_valid_padding > 0;
            return float(3 * (padded && h > 10 ? h - 10 : h) * (padded && w > 10 ? w - 10 : w));
        };
        const bool use_decoupled_appearance_loss =
            raw_rendered.is_valid() &&
            raw_rendered.numel() > 0 &&
            opt_params.lambda_dssim > 0.0f;

        const lfs::gpu_ops::PhotoParams params{
            .path = photometric_path(false, use_decoupled_appearance_loss, opt_params.lambda_dssim),
            .ssim_weight = opt_params.lambda_dssim,
            .valid_padding = true,
            .blur_sigma = blur_sigma_,
            .calibration_fit = fit != nullptr,
            .maps = densify_map,
        };
        training_ops_->photometric->evaluate(
            photo_saved_, corrected, raw_rendered, gt_image, photo_mask_, params,
            photo_loss_, photo_grad_corrected_, photo_grad_raw_);
        std::optional<RawGradientResidual> raw_residual;
        if (fit)
            fit->accumulate(corrected, photo_grad_raw_.is_valid() ? (photo_grad_corrected_ + photo_grad_raw_) : photo_grad_corrected_, {}, photometric_value_count(), photometric_valid_padding);
        add_gradient_residual(corrected, gt_image, raw_rendered, {}, opt_params, iteration,
                              photo_loss_, photo_grad_corrected_, raw_residual);
        return PhotometricLossResult{
            .loss = std::move(photo_loss_),
            .grad_corrected = std::move(photo_grad_corrected_),
            .grad_raw = std::move(photo_grad_raw_),
            .raw_residual = raw_residual};
    }

    lfs::Status Trainer::refresh_masks_from_dataset() {
        if (params_.optimization.mask_mode == lfs::core::param::MaskMode::None) {
            return {};
        }

        std::vector<std::shared_ptr<lfs::core::Camera>> cameras;
        if (train_dataset_) {
            const auto& train_cams = train_dataset_->get_cameras();
            cameras.insert(cameras.end(), train_cams.begin(), train_cams.end());
        }
        if (val_dataset_) {
            const auto& val_cams = val_dataset_->get_cameras();
            cameras.insert(cameras.end(), val_cams.begin(), val_cams.end());
        }
        if (cameras.empty()) {
            return {};
        }

        const auto associated = lfs::io::associate_dataset_masks(
            cameras,
            params_.dataset.data_path,
            {.fail_on_ambiguous_mask = true, .images_folder = params_.dataset.images},
            &mask_discovery_cache_);
        if (!associated) {
            return lfs::Status::failure(associated.error());
        }
        if (associated->masks_bound > 0) {
            LOG_INFO("Discovered and bound {} mask file(s) from dataset folder",
                     associated->masks_bound);
        }
        return {};
    }

    std::expected<void, std::string> Trainer::validate_masks() {
        const auto& opt = params_.optimization;
        if (opt.mask_mode == lfs::core::param::MaskMode::None || !train_dataset_) {
            return {};
        }
        if (auto refreshed = refresh_masks_from_dataset(); !refreshed) {
            return std::unexpected(std::string(refreshed.error().user_message()));
        }

        const bool effective_invert = training_inverts_masks(opt.mask_mode, opt.invert_masks);
        if (effective_invert != opt.invert_masks) {
            LOG_WARN("invert_masks is ignored in SegmentAndIgnore mode (would scramble the mask bands)");
            params_.optimization.invert_masks = effective_invert;
        }

        // AlphaConsistent evaluation does not use masks. With eval_all, the
        // validation cameras are already included in the training set.
        const bool validate_eval = !opt.eval_all && opt.mask_mode != lfs::core::param::MaskMode::AlphaConsistent;
        for (const auto* dataset : {train_dataset_.get(), validate_eval ? val_dataset_.get() : nullptr}) {
            if (!dataset)
                continue;
            for (const auto& cam : dataset->get_cameras()) {
                if (!cam || !cam->has_mask())
                    continue;
                const auto mask_paths =
                    cam->has_in_memory_mask() ? cam->extra_mask_paths() : cam->all_mask_paths();
                if (mask_paths.empty())
                    continue;
                // Masks can be enabled after loading. Compare actual file sizes,
                // since camera metadata may describe a larger source image.
                const auto [img_w, img_h, img_c] = lfs::core::get_image_info(cam->image_path());
                for (const auto& mask_path : mask_paths) {
                    if (mask_path.empty())
                        continue;
                    const auto [mask_w, mask_h, mask_c] = lfs::core::get_image_info(mask_path);
                    if (img_w != mask_w || img_h != mask_h) {
                        return std::unexpected(std::format(
                            "Mask '{}' is {}x{} but image '{}' is {}x{}",
                            lfs::core::path_to_utf8(mask_path.filename()), mask_w, mask_h,
                            cam->image_name(), img_w, img_h));
                    }
                }
            }
        }

        size_t alpha_count = 0;
        size_t masks_found = 0;
        for (const auto& cam : train_dataset_->get_cameras()) {
            if (cam && cam->has_alpha())
                ++alpha_count;
            if (cam && cam->has_mask())
                ++masks_found;
        }

        // Sidecar masks take precedence over the alpha channel (see dataset prefetch),
        // so report them first; alpha-as-mask only covers cameras without a sidecar.
        if (masks_found > 0) {
            LOG_INFO("Found {} masks{}", masks_found, opt.invert_masks ? " (inverted)" : "");
            return {};
        }

        if (opt.use_alpha_as_mask && alpha_count > 0) {
            LOG_INFO("Using alpha channel as mask source ({}/{} cameras){}",
                     alpha_count, train_dataset_->get_cameras().size(),
                     opt.invert_masks ? " (inverted)" : "");
            return {};
        }

        // A day of a masked capture can have no masked photo; it trains unmasked, as it did in the run over all days.
        if (params_.dataset.capture_day && scene_ &&
            std::ranges::any_of(scene_->getAllCameras(), [&](const auto& cam) {
                return cam && (cam->has_mask() || (opt.use_alpha_as_mask && cam->has_alpha()));
            })) {
            LOG_INFO("No photo of {} has a mask; they train unmasked, as in the run over all days",
                     format_capture_day(*params_.dataset.capture_day));
            return {};
        }

        // Valid configured --camera-mask selectors can exclusively target excluded or evaluation cameras;
        // allow the remaining training cameras to train unmasked while preserving the configured selectors.
        if (!params_.dataset.camera_masks.empty() && scene_ &&
            std::ranges::any_of(scene_->getAllCameras(), [](const auto& cam) {
                return cam && cam->has_mask();
            })) {
            LOG_INFO("Configured camera masks apply only to excluded or evaluation cameras; active training cameras train unmasked");
            return {};
        }

        // Clearing remembered --camera-mask with --camera-mask=none disables implicit masking when no other masks exist.
        if (params_.overrides.has_dataset_key("camera_masks") &&
            params_.dataset.camera_masks.empty() &&
            !params_.overrides.has_optimization_key("mask_mode")) {
            LOG_INFO("Cleared remembered camera masks via --camera-mask=none and no other masks remain; disabling mask mode");
            params_.optimization.mask_mode = lfs::core::param::MaskMode::None;
            return {};
        }

        const auto path_str = lfs::core::path_to_utf8(params_.dataset.data_path);
        if (opt.use_alpha_as_mask) {
            return std::unexpected(std::format(
                "Mask mode enabled with use_alpha_as_mask but no images have alpha and no mask files found in {}/masks/",
                path_str));
        }
        return std::unexpected(std::format(
            "Mask mode enabled but no masks found in {}/masks/",
            path_str));
    }

    std::expected<Trainer::MaskLossResult, std::string> Trainer::compute_photometric_loss_with_mask(
        const lfs::core::Tensor& corrected,
        const lfs::core::Tensor& gt_image,
        const lfs::core::Tensor& mask,
        const lfs::core::Tensor& roi_weight,
        const lfs::core::Tensor& alpha,
        const lfs::core::param::OptimizationParameters& opt_params,
        const lfs::core::Tensor& raw_rendered,
        const lfs::core::Tensor& structure_map, const int iteration, const lfs::core::Camera* const structure_camera,
        CalibrationCorrection* fit, const FaceWeights& face, const gpu_ops::PhotoMaps densify_map) {

        using namespace lfs::core;
        constexpr float ALPHA_CONSISTENCY_WEIGHT = 10.0f;

        const auto mode = opt_params.mask_mode;
        const bool has_user_mask = mask.is_valid() && mask.numel() > 0;
        const bool has_roi_weight = roi_weight.is_valid() && roi_weight.numel() > 0;
        const Tensor mask_2d =
            has_user_mask && mask.ndim() == 3 ? mask.squeeze(0) : mask;

        if (has_roi_weight) {
            LFS_ASSERT_MSG(
                roi_weight.ndim() == 2 && (roi_weight.dtype() == DataType::Float32 ||
                                           (!has_user_mask && roi_weight.dtype() == DataType::UInt8)),
                "Expected a 2D float ROI or standalone binary lens mask");
        }

        const bool user_masks_photometric =
            has_user_mask &&
            (mode == param::MaskMode::Segment ||
             mode == param::MaskMode::Ignore ||
             mode == param::MaskMode::SegmentAndIgnore);

        // Same condition as normal_supervision_started in train_step: the normal terms, and the float
        // weight they read, only exist on the steps that run them.
        const bool normal_supervision_started =
            !popspa_optimizing() && normal_supervision_active(iteration) &&
            (!lidar_priors_active_ ||
             pipelined_prior_step_hint_.value_or((iteration % kLidarPriorStride) == 0));
        const bool normal_terms_on =
            (opt_params.use_depth_loss &&
             (opt_params.depth_loss_weight > 0.0f ||
              (opt_params.use_lidar_priors && opt_params.lidar_depth_weight > 0.0f))) ||
            (normal_supervision_started &&
             (opt_params.normal_loss_weight > 0.0f || opt_params.normal_consistency_weight > 0.0f));

        // Fused mask preprocess: SegmentAndIgnore band remap + optional ROI → one kernel.
        // Steady state is allocation-free via mask_preprocess_workspace_ (grow-only).
        // Split views need float weights; otherwise a byte mask without normal terms passes through.
        const bool split = face.measure.is_valid();
        const Tensor base_photometric_weight = losses::fuse_photometric_mask_weight(
            mask_preprocess_workspace_,
            user_masks_photometric ? mask_2d : Tensor{},
            roi_weight,
            mode == param::MaskMode::SegmentAndIgnore,
            split || (user_masks_photometric && normal_terms_on));

        const Tensor photo_measure = split && user_masks_photometric && face.retained_scale != 1.f ? face.measure * face.retained_scale : face.measure;
        const bool use_censored_clipping = opt_params.use_exposure_correction;
        Tensor grad_residual_weight = base_photometric_weight;
        Tensor photometric_weight = base_photometric_weight;
        float base_denominator = 0.0f;
        Tensor gpu_base_denominator;
        const auto normalize_by_base_weight = [&] {
            const int height = static_cast<int>(gt_image.shape()[1]);
            const int width = static_cast<int>(gt_image.shape()[2]);
            const bool valid_padding = opt_params.lambda_dssim > 0.0f;
            // The warp's validity changes this weight every step, so its sum stays on the GPU. The warning about
            // empty masks below is the one reader that needs it here.
            const bool warns_empty = has_user_mask && mode == param::MaskMode::Ignore && !use_censored_clipping &&
                                     !empty_ignore_mask_warned_;
            if (fit && base_photometric_weight.is_valid()) {
                if (!warns_empty && training_ops_ && training_ops_->photometric && training_ops_->photometric->gpu_denominator)
                    gpu_base_denominator = kernels::structure_base_denominator_gpu(base_photometric_weight);
                else
                    base_denominator = kernels::structure_base_denominator(base_photometric_weight, height, width, valid_padding);
            } else if (structure_camera) {
                base_denominator = structure_denominators_.get(
                    structure_camera->uid(),
                    structure_weight_inputs(*structure_camera, user_masks_photometric,
                                            has_roi_weight ? std::optional<float>(opt_params.cropbox_loss_weight) : std::nullopt,
                                            user_masks_photometric && normal_terms_on, opt_params),
                    base_photometric_weight, height, width, valid_padding);
            } else {
                base_denominator = kernels::structure_base_denominator(base_photometric_weight, height, width, valid_padding);
            }
        };
        if (use_censored_clipping) {
            grad_residual_weight = losses::apply_censored_clipping_weight(
                mask_preprocess_workspace_, base_photometric_weight, gt_image);
            photometric_weight = grad_residual_weight;
            if (!split)
                normalize_by_base_weight();
        }
        if (split) {
            base_denominator = 3.f * face.measure.numel();
            if (!structure_map.is_valid())
                photometric_weight = photometric_weight * photo_measure;
        }
        if (structure_map.is_valid()) {
            const bool valid_padding = !base_photometric_weight.is_valid() && opt_params.lambda_dssim > 0.0f;
            if (photo_measure.is_valid())
                training_ops_->structure->measured_photometric_weight(
                    structure_map, photometric_weight, photo_measure, thin_structure_weight_buffer_,
                    opt_params.thin_structure_weight, valid_padding);
            else
                kernels::structure_photometric_weight(
                    structure_map, photometric_weight, thin_structure_weight_buffer_,
                    opt_params.thin_structure_weight, valid_padding);
            photometric_weight = thin_structure_weight_buffer_;
            if (base_denominator <= 0.0f && !gpu_base_denominator.is_valid())
                normalize_by_base_weight();
        }

        Tensor loss, grad_corrected, grad_raw, grad_alpha, mask_regularization_loss;
        std::optional<RawGradientResidual> raw_residual;
        const bool use_decoupled_appearance_loss =
            raw_rendered.is_valid() &&
            raw_rendered.numel() > 0 &&
            opt_params.lambda_dssim > 0.0f;

        if (photometric_weight.is_valid()) {
            if (training_ops_ == nullptr || training_ops_->photometric == nullptr) {
                const auto reason = unavailable_training_family(
                    core::default_gpu_backend(), Family::Photometric);
                return std::unexpected(reason.value_or("Photometric training ops are unavailable"));
            }
            lfs::gpu_ops::PhotoParams photo_params{
                .path = photometric_path(true, use_decoupled_appearance_loss, opt_params.lambda_dssim),
                .ssim_weight = opt_params.lambda_dssim,
                .valid_padding = true,
                .denominator = base_denominator,
                .blur_sigma = blur_sigma_,
                .calibration_fit = fit != nullptr,
                .gpu_denominator = gpu_base_denominator,
                .maps = densify_map,
            };
            // The windows of a split view must not read the pixels its masks exclude.
            if (split && training_ops_->photometric->window_validity)
                photo_params.window_validity = grad_residual_weight;
            training_ops_->photometric->evaluate(
                photo_saved_, corrected, raw_rendered, gt_image, photometric_weight, photo_params,
                loss, grad_corrected, grad_raw);

            if (use_censored_clipping && grad_corrected.is_valid()) {
                const float hinge_weight = std::max(0.0f, 1.0f - opt_params.lambda_dssim);
                if (hinge_weight > 0.0f) {
                    const Tensor hinge_loss = losses::add_censored_clipping_hinge(
                        mask_preprocess_workspace_,
                        corrected,
                        gt_image,
                        split ? base_photometric_weight * photo_measure : base_photometric_weight,
                        grad_corrected,
                        hinge_weight);
                    loss = loss + hinge_loss;
                }
            }

            if (fit)
                fit->accumulate(corrected, grad_raw.is_valid() ? grad_corrected + grad_raw : grad_corrected,
                                photometric_weight, photo_saved_.mask_denominator, 0, gpu_base_denominator);

            // The loss already reads this normalization; epsilon alone means no contributing pixels.
            if (has_user_mask && mode == param::MaskMode::Ignore && !use_censored_clipping &&
                !empty_ignore_mask_warned_ && photo_saved_.empty_mask) {
                empty_ignore_mask_warned_ = true;
                LOG_WARN("Effective ignore mask excludes every pixel in a training view: no photometric supervision. "
                         "If all views are masked out, zero loss does not indicate a trained model. "
                         "Check mask threshold and inversion.");
            }

            if (has_user_mask &&
                (mode == param::MaskMode::Segment || mode == param::MaskMode::SegmentAndIgnore) &&
                alpha.is_valid()) {
                const Tensor alpha_2d = alpha.ndim() == 3 ? alpha.squeeze(0) : alpha;
                // Fused: band remap + (1-mask)^power + mean/grad (single kernel).
                const auto penalty = losses::fuse_mask_opacity_penalty(
                    mask_preprocess_workspace_,
                    alpha_2d,
                    mask_2d,
                    split ? roi_weight * face.measure : roi_weight,
                    opt_params.mask_opacity_penalty_power,
                    opt_params.mask_opacity_penalty_weight,
                    mode == param::MaskMode::SegmentAndIgnore);
                grad_alpha = penalty.grad_alpha;
                loss = loss + penalty.loss;
                mask_regularization_loss = penalty.loss;
            }
        } else {
            auto fallback = compute_photometric_loss_with_gradient(corrected, gt_image, opt_params, raw_rendered,
                                                                   iteration, fit, densify_map);
            if (!fallback) {
                return std::unexpected(fallback.error());
            }
            if (has_user_mask && mode == param::MaskMode::AlphaConsistent) {
                loss = fallback->loss;
                grad_corrected = fallback->grad_corrected;
                grad_raw = fallback->grad_raw;
                raw_residual = fallback->raw_residual;
            } else {
                return MaskLossResult{
                    .loss = fallback->loss,
                    .grad_corrected = fallback->grad_corrected,
                    .grad_raw = fallback->grad_raw,
                    .raw_residual = fallback->raw_residual,
                    .grad_alpha = {}};
            }
        }

        if (has_user_mask && mode == param::MaskMode::AlphaConsistent && alpha.is_valid()) {
            const Tensor alpha_2d = alpha.ndim() == 3 ? alpha.squeeze(0) : alpha;
            // Fused: abs/sign + optional ROI + mean/grad (single kernel).
            const auto alpha_term = losses::fuse_alpha_consistent(
                mask_preprocess_workspace_,
                alpha_2d,
                mask_2d,
                split ? roi_weight * face.measure : roi_weight,
                ALPHA_CONSISTENCY_WEIGHT);
            loss = loss + alpha_term.loss;
            grad_alpha = alpha_term.grad_alpha;
            mask_regularization_loss = alpha_term.loss;
        }

        if (photometric_weight.is_valid())
            add_gradient_residual(corrected, gt_image, raw_rendered, grad_residual_weight,
                                  opt_params, iteration, loss, grad_corrected, raw_residual, photo_measure);

        Tensor normal_weight;
        if (normal_terms_on) {
            if (has_user_mask && mode == param::MaskMode::AlphaConsistent) {
                const Tensor roi_f32 =
                    has_roi_weight && roi_weight.dtype() != DataType::Float32
                        ? roi_weight.to(DataType::Float32)
                        : roi_weight;
                const Tensor alpha_mask_weight = losses::fuse_photometric_mask_weight(
                    mask_preprocess_workspace_, mask_2d, roi_f32, /*segment_and_ignore=*/false,
                    /*require_float=*/true);
                normal_weight = split ? alpha_mask_weight * photo_measure : alpha_mask_weight;
            } else if (split || user_masks_photometric) {
                normal_weight = split ? base_photometric_weight * photo_measure : base_photometric_weight;
            } else if (has_roi_weight) {
                normal_weight = roi_weight.dtype() == DataType::Float32
                                    ? roi_weight
                                    : roi_weight.to(DataType::Float32);
            }
            if (normal_weight.is_valid() && has_user_mask &&
                (mode == param::MaskMode::Ignore || mode == param::MaskMode::SegmentAndIgnore)) {
                const int short_side = static_cast<int>(
                    std::min(normal_weight.shape()[0], normal_weight.shape()[1]));
                if (short_side >= 128) {
                    const int halo_radius = std::clamp(short_side / 100, 4, 10);
                    normal_weight = losses::erode_normal_ignore_halo(
                        mask_preprocess_workspace_, normal_weight, mask_2d,
                        mode == param::MaskMode::SegmentAndIgnore, halo_radius);
                }
            }
        }

        return MaskLossResult{
            .loss = loss,
            .grad_corrected = grad_corrected,
            .grad_raw = grad_raw,
            .raw_residual = raw_residual,
            .grad_alpha = grad_alpha,
            .normal_pixel_weight = normal_weight,
            .photometric_pixel_weight = grad_residual_weight,
            .mask_regularization_loss = mask_regularization_loss};
    }

    // Returns GPU tensor for loss - NO SYNC!
    std::expected<lfs::core::Tensor, std::string> Trainer::compute_scale_reg_loss(
        lfs::core::SplatData& splatData,
        AdamOptimizer& optimizer,
        const lfs::core::param::OptimizationParameters& opt_params) {
        lfs::training::losses::ScaleRegularization::Params params{.weight = opt_params.scale_reg};
        return lfs::training::losses::ScaleRegularization::forward(splatData.scaling_raw(), optimizer.get_grad(ParamType::Scaling), params);
    }

    // Returns GPU tensor for loss - NO SYNC!
    std::expected<lfs::core::Tensor, std::string> Trainer::compute_opacity_reg_loss(
        lfs::core::SplatData& splatData,
        AdamOptimizer& optimizer,
        const lfs::core::param::OptimizationParameters& opt_params) {
        lfs::training::losses::OpacityRegularization::Params params{.weight = opt_params.opacity_reg};
        return lfs::training::losses::OpacityRegularization::forward(splatData.opacity_raw(), optimizer.get_grad(ParamType::Opacity), params);
    }

    bool Trainer::morton_reorder_due(const int iter) const {
        return morton::should_reorder(
            iter,
            params_.optimization.morton_reorder_interval,
            params_.optimization.stop_refine);
    }

    void Trainer::maybe_morton_reorder(const int iter) {
        if (!strategy_ || params_.optimization.morton_reorder_interval == 0) {
            return;
        }
        auto& model = strategy_->get_model();
        const size_t n = static_cast<size_t>(model.size());
        const bool scheduled = morton_reorder_due(iter);
        bool growth_due = false;
        bool refine_cadence_due = false;
        if (!scheduled && strategy_->is_refining(iter) && iter > 0 &&
            static_cast<size_t>(iter) <= params_.optimization.stop_refine && n >= 500000) {
            if (last_morton_size_ == 0) {
                growth_due = (n >= 1000000);
            } else {
                const size_t step_threshold =
                    last_morton_size_ + std::max<size_t>(500000, last_morton_size_ / 5);
                const size_t max_cap =
                    params_.optimization.max_cap > 0
                        ? static_cast<size_t>(params_.optimization.max_cap)
                        : 0;
                const bool hit_cap_with_tail =
                    max_cap > 0 && n >= max_cap && n >= last_morton_size_ + 250000;
                growth_due = (n >= step_threshold) || hit_cap_with_tail;
            }
            constexpr int kActiveRefineMortonCadence = 1500;
            refine_cadence_due = (iter - last_morton_iter_) >= kActiveRefineMortonCadence;
            // A scheduled reorder within kScheduledMortonLead steps stands in for the cadence one.
            constexpr std::size_t kScheduledMortonLead = 500;
            const std::size_t interval = params_.optimization.morton_reorder_interval;
            const std::size_t next_scheduled = (static_cast<std::size_t>(iter) / interval + 1) * interval;
            if (next_scheduled - static_cast<std::size_t>(iter) < kScheduledMortonLead &&
                next_scheduled <= params_.optimization.stop_refine) {
                refine_cadence_due = false;
            }
        }
        if (!scheduled && !growth_due && !refine_cadence_due) {
            return;
        }
        if (training_session_ops().release_workspaces_before_reorder) {
            // Backward has consumed the saved frame; its inputs and scratch
            // must not overlap the temporary reordered model and optimizer. Steps
            // without a reorder keep them: they hold the buffer sizes of the scene.
            if (training_ops_ && training_ops_->fast) {
                training_ops_->fast->release(fast_saved_);
                training_ops_->fast->release_caches(fast_saved_);
            }
            if (training_ops_ && training_ops_->gsplat) {
                training_ops_->gsplat->release(gsplat_saved_);
                training_ops_->gsplat->release_caches(gsplat_saved_);
            }
        }
        const auto res = morton::apply_morton_reorder(
            model, &strategy_->get_optimizer(), lfs::core::TensorExecutionTarget::current(),
            [this, n](const morton::RowVisitor& visit) {
                strategy_->for_each_gaussian_row(visit);
                if (lidar_priors_) {
                    lidar_priors_->for_each_splat_mask(visit, n);
                }
            });
        if (res.applied) {
            last_morton_size_ = n;
            last_morton_iter_ = iter;
            if (skybox_)
                skybox_->sky_votes().views = 0;
            if (lidar_priors_) {
                lidar_priors_->ops().reset_freespace(lidar_priors_->state());
            }
        }
    }

    bool Trainer::sky_floater_prune_due(const int iter, const bool refining,
                                        const lfs::core::param::OptimizationParameters& opt) const {
        if (opt.bg_mode != lfs::core::param::BackgroundMode::Skysphere || !strategy_ || !skybox_ ||
            skybox_->is_closed_black() || !skybox_->sky_votes().vis.is_valid() ||
            skybox_->sky_votes().vis.numel() != static_cast<size_t>(strategy_->get_model().size()))
            return false;
        const int views = skybox_->sky_votes().views;
        // A full window holds a sixteenth of the views (24 to 600); a refinement settles for the views since the last.
        const int stop_refine = static_cast<int>(opt.stop_refine);
        const int target = std::clamp(static_cast<int>((train_dataset_ ? train_dataset_->size() : 0) / 16), 24, 600);
        if (lidar_priors_active_)
            return !opt.gut && refining && iter >= 3500 && views >= target;
        const lfs::core::param::SchedulePolicy schedule(opt);
        return ((refining && iter >= schedule.sky_prune_refine_start && iter <= stop_refine) ||
                (!refining && iter >= schedule.sky_prune_start && iter < stop_refine)) &&
               views >= (refining ? std::min(target, std::max(24, static_cast<int>(opt.refine_every) - 10))
                                  : target);
    }

    void Trainer::spend_sky_votes(const int iter, const bool refining,
                                  const lfs::core::param::OptimizationParameters& opt) {
        if (sky_floater_prune_due(iter, refining, opt)) {
            auto& model = strategy_->get_model();
            auto& votes = skybox_->sky_votes();
            size_t killed = 0;
            if (lidar_priors_active_) {
                killed = skybox_->suppress_sky_floaters(
                    model.means(), model.sh0(), model.opacity_raw(), votes.vis, votes.sky, votes.fg,
                    sky_capture_center_, /*min_vis=*/3, /*min_sky_ratio=*/0.85f, /*far_uncond_radius=*/0.0f);
            } else {
                lfs::core::Tensor frozen_mask;
                if (model.has_frozen_ranges())
                    frozen_mask = make_frozen_mask(model, static_cast<size_t>(model.size()), model.opacity_raw().device());
                killed = skybox_->suppress_sfm_sky_redundant(
                    model.opacity_raw(), votes.vis, votes.sky, votes.fg, /*min_vis=*/refining ? 4 : 5,
                    /*min_sky_hits=*/3, /*min_sky_to_fg_ratio=*/3, frozen_mask);
            }
            if (killed > 0)
                LOG_INFO("Sky floater multi-view prune at iter {}: suppressed {} splats ({} views)", iter, killed,
                         votes.views);
            votes.views = 0;
        }
        if (skybox_ && refining && !(lidar_priors_active_ && opt.gut))
            skybox_->sky_votes().views = 0;
    }

    void Trainer::setCropBoxSnapshot(std::optional<TrainingCropBoxGeometry> geometry) {
        std::lock_guard lock(cropbox_publish_mutex_);
        cropbox_published_ = std::move(geometry);
        cropbox_published_mode_.store(true, std::memory_order_release);
    }

    std::optional<TrainingCropBoxGeometry> Trainer::current_cropbox() const {
        if (cropbox_published_mode_.load(std::memory_order_acquire)) {
            std::lock_guard lock(cropbox_publish_mutex_);
            return cropbox_published_;
        }
        return scene_ ? resolve_training_cropbox_geom(*scene_) : std::nullopt;
    }

    void Trainer::refresh_cropbox_snapshot() {
        cropbox_ = current_cropbox();
        if (!cropbox_ || !cropbox_->is_polygon()) {
            cropbox_polygon_device_ = {};
            cropbox_polygon_uploaded_.clear();
            return;
        }
        // The weight map takes the outline on the host or the device, by backend.
        if (training_ops_ != nullptr && training_ops_->training_image != nullptr &&
            !training_ops_->training_image->roi_polygon) {
            throw std::runtime_error(std::format(
                "{} training does not support a crop polygon as the region of interest. "
                "Use a crop box or train with the CUDA or Vulkan backend.",
                core::gpu_backend_name(core::default_gpu_backend())));
        }
        if (cropbox_polygon_uploaded_ != cropbox_->polygon || !cropbox_polygon_device_.is_valid()) {
            std::vector<float> outline;
            outline.reserve(cropbox_->polygon.size() * 2);
            for (const glm::vec2& vertex : cropbox_->polygon)
                outline.insert(outline.end(), {vertex.x, vertex.y});
            cropbox_polygon_device_ =
                lfs::core::Tensor::from_vector(outline, {cropbox_->polygon.size(), size_t{2}}, lfs::core::Device::GPU);
            cropbox_polygon_uploaded_ = cropbox_->polygon;
        }
    }

    std::optional<TrainingCropBoxGeometry> Trainer::export_cropbox() const {
        if (!getParams().optimization.crop_to_cropbox)
            return std::nullopt;
        return current_cropbox();
    }

    namespace {
        // Reuses a row buffer across steps; it only grows.
        lfs::core::Tensor bool_rows(lfs::core::Tensor& buffer, const size_t n) {
            if (!buffer.is_valid() || buffer.numel() < n) {
                buffer = lfs::core::Tensor::empty(
                    {std::max<size_t>(n, buffer.is_valid() ? buffer.numel() * 5 / 4 : 0)},
                    lfs::core::Device::GPU, lfs::core::DataType::Bool);
            }
            return buffer.slice(0, 0, n);
        }

        lfs::core::Tensor deleted_rows(const lfs::core::SplatData& model) {
            const auto& deleted = model.deleted();
            return deleted.is_valid() && deleted.numel() == static_cast<size_t>(model.size())
                       ? deleted.contiguous()
                       : lfs::core::Tensor{};
        }

        // polygon: the region's outline on the device, for a crop polygon.
        lfs::training::RoiBox roi_box(const TrainingCropBoxGeometry& geometry, const lfs::core::Tensor& polygon) {
            return {geometry.model_to_cropbox, geometry.min, geometry.max, geometry.inverse,
                    geometry.is_polygon() ? polygon : lfs::core::Tensor{}};
        }

        // Camera centres [M,3] in crop-box space.
        lfs::core::Tensor centres_in_box(const lfs::core::Tensor& centres, const glm::mat4& world_to_cropbox) {
            const glm::mat4& w2b = world_to_cropbox;
            const auto rotation_t = lfs::core::Tensor::from_vector(
                {w2b[0][0], w2b[0][1], w2b[0][2], w2b[1][0], w2b[1][1], w2b[1][2], w2b[2][0], w2b[2][1], w2b[2][2]},
                {3, 3}, lfs::core::Device::GPU);
            const auto translation = lfs::core::Tensor::from_vector(
                {w2b[3][0], w2b[3][1], w2b[3][2]}, {1, 3}, lfs::core::Device::GPU);
            return (centres.matmul(rotation_t) + translation).contiguous();
        }

        lfs::Status stage_headless_skybox_view_default(lfs::io::project::ProjectDocument& document,
                                                       const bool explicit_mode = false) {
            const auto existing_mode = document.view().dom().get<int>("render_settings.environment_mode");
            const auto existing_skysphere = document.view().dom().get<bool>("render_settings.environment_mode_skysphere");
            const auto existing_explicit = document.view().dom().get<bool>("render_settings.environment_mode_explicit");
            if ((existing_mode && *existing_mode != 0) || existing_skysphere.value_or(false) ||
                (existing_explicit && *existing_explicit))
                return {};
            if (auto s = document.edit_view().dom().set("render_settings.environment_mode", 0); !s)
                return lfs::Status::failure(std::move(s).error().with_context(
                    "stage default headless skybox view mode", LFS_SOURCE_SITE_CURRENT()));
            if (auto s = document.edit_view().dom().set("render_settings.environment_mode_skysphere", true); !s)
                return lfs::Status::failure(std::move(s).error().with_context(
                    "stage default headless skybox view skysphere flag", LFS_SOURCE_SITE_CURRENT()));
            if (auto s = document.edit_view().dom().set("render_settings.environment_mode_explicit", explicit_mode); !s)
                return lfs::Status::failure(std::move(s).error().with_context(
                    "stage default headless skybox view mode explicitness", LFS_SOURCE_SITE_CURRENT()));
            return {};
        }

        lfs::Status stage_embedded_geometry_metadata(lfs::io::project::ProjectDocument& document,
                                                     const lfs::core::Uuid& node_uuid,
                                                     const std::string_view fourcc,
                                                     const std::string_view reason) {
            auto& project = document.edit_project();
            bool has_decision = false;
            if (const auto decisions = project.embed_decisions()) {
                has_decision = std::ranges::any_of(*decisions, [&](const auto& d) {
                    return d.node_uuid == node_uuid && d.payload_fourcc == fourcc &&
                           d.decision == "embedded" && !d.reference_uuid;
                });
            }
            if (!has_decision) {
                if (auto s = project.upsert_embed_decision({
                        .uuid = node_uuid,
                        .node_uuid = node_uuid,
                        .payload_fourcc = std::string(fourcc),
                        .decision = "embedded",
                        .reference_uuid = std::nullopt,
                        .reason = std::string(reason),
                    });
                    !s) {
                    return lfs::Status::failure(std::move(s).error().with_context(
                        "stage extra geometry embed decision", LFS_SOURCE_SITE_CURRENT()));
                }
            }
            bool has_provenance = false;
            if (const auto provenance = project.embedded_payload_provenance()) {
                has_provenance = std::ranges::any_of(*provenance, [&](const auto& p) {
                    return p.node_uuid == node_uuid && p.fourcc == fourcc;
                });
            }
            if (!has_provenance) {
                if (auto s = project.upsert_embedded_payload_provenance({
                        .uuid = node_uuid,
                        .node_uuid = node_uuid,
                        .fourcc = std::string(fourcc),
                        .import_locator = {.preferred = std::format("generated:{}", node_uuid.to_string()),
                                           .base = lfs::io::project::LocatorBase::Absolute,
                                           .absolute_fallback = std::nullopt},
                        .import_fingerprint = {.kind = lfs::io::project::FingerprintKind::File},
                        .content_xxh3_128 = {},
                    });
                    !s) {
                    return lfs::Status::failure(std::move(s).error().with_context(
                        "stage extra geometry provenance", LFS_SOURCE_SITE_CURRENT()));
                }
            }
            return {};
        }

        lfs::Status stage_skybox_background_node(lfs::io::project::ProjectDocument& document,
                                                 const lfs::io::project::SplatChapterPayload& payload) {
            const auto nodes = document.scene_graph().nodes();
            const auto train_uuid = document.scene_graph().training_model_uuid();
            if (!nodes || !train_uuid || !*train_uuid)
                return {};
            const lfs::io::project::SceneNodeRecord* model_rec = nullptr;
            const lfs::io::project::SceneNodeRecord* existing_bg = nullptr;
            for (const auto& rec : *nodes) {
                if (rec.uuid == **train_uuid)
                    model_rec = &rec;
                if (rec.type == "splat" && lfs::core::is_skybox_background_node_name(rec.name))
                    existing_bg = &rec;
            }
            if (!model_rec)
                return {};
            std::uint32_t sibling_count = 0;
            for (const auto& rec : *nodes)
                sibling_count += static_cast<std::uint32_t>(rec.parent_uuid == model_rec->parent_uuid);

            lfs::io::project::SceneNodeRecord bg_rec = existing_bg ? *existing_bg : lfs::io::project::SceneNodeRecord{};
            if (!existing_bg) {
                bg_rec.uuid = lfs::core::generate_uuid_v4();
                bg_rec.type = "splat";
                bg_rec.name = std::string(lfs::core::kSkyboxBackgroundNodeName);
                bg_rec.parent_uuid = model_rec->parent_uuid;
                bg_rec.child_order = sibling_count;
                bg_rec.local_transform = model_rec->local_transform;
                bg_rec.visible = true;
                bg_rec.locked = false;
            }
            bg_rec.payload = lfs::io::project::PayloadBinding{
                .fourcc = "SPLT",
                .instance_uuid = bg_rec.uuid,
                .reference_uuid = std::nullopt,
                .source_kind = "generated",
            };
            if (auto s = document.edit_scene_graph().upsert_node(bg_rec); !s)
                return lfs::Status::failure(std::move(s).error().with_context(
                    "stage skybox background scene node", LFS_SOURCE_SITE_CURRENT()));
            if (auto s = document.set_splat(bg_rec.uuid, payload); !s)
                return lfs::Status::failure(std::move(s).error().with_context(
                    "stage skybox background splat payload", LFS_SOURCE_SITE_CURRENT()));
            if (!document.view().dom().get<bool>("render_settings.environment_mode_explicit").value_or(false)) {
                if (auto s = document.edit_view().dom().set("render_settings.environment_mode", 0); !s)
                    return lfs::Status::failure(std::move(s).error().with_context(
                        "stage skysphere view environment mode", LFS_SOURCE_SITE_CURRENT()));
                if (auto s = document.edit_view().dom().set("render_settings.environment_mode_skysphere", false); !s)
                    return lfs::Status::failure(std::move(s).error().with_context(
                        "stage skysphere view skysphere flag", LFS_SOURCE_SITE_CURRENT()));
                if (auto s = document.edit_view().dom().set("render_settings.environment_mode_explicit", true); !s)
                    return lfs::Status::failure(std::move(s).error().with_context(
                        "stage skysphere view explicit flag", LFS_SOURCE_SITE_CURRENT()));
            }
            return stage_embedded_geometry_metadata(
                document, bg_rec.uuid, "SPLT", "generated skysphere background shell");
        }

        struct StagedTrainingExtraSplat {
            lfs::core::Uuid uuid;
            std::shared_ptr<const lfs::io::project::SplatChapterPayload> payload;
            bool is_skybox_background = false;
        };

        struct StagedTrainingExtraGeometry {
            lfs::io::project::ScenePayloadBindings bindings;
            std::vector<StagedTrainingExtraSplat> splats;
            std::vector<std::pair<lfs::core::Uuid, lfs::io::project::PointCloudPayload>> point_clouds;
            std::vector<std::pair<lfs::core::Uuid, lfs::io::project::MeshPayload>> meshes;
            std::optional<lfs::Error> capture_error;
        };
    } // namespace

    const CornerWedges* Trainer::corner_wedges_of(const lfs::core::Camera& camera, const lfs::core::Tensor& photo) {
        if (camera.has_alpha())
            return nullptr;
        const int height = static_cast<int>(photo.shape()[1]);
        const int width = static_cast<int>(photo.shape()[2]);
        auto& cached = corner_wedges_[camera.uid()];
        if (cached.height != height || cached.width != width)
            cached = {.height = height, .width = width, .wedges = find_corner_wedges(photo, kResampledPhotoReach)};
        return cached.wedges ? &*cached.wedges : nullptr;
    }

    void Trainer::install_cropbox_view_damping(
        lfs::core::SplatData& model,
        AdamOptimizer& optimizer,
        const lfs::core::Camera& camera) {
        const float scale = params_.optimization.cropbox_lr_scale;
        optimizer.set_cropbox_lr_scale(scale);
        const size_t n = static_cast<size_t>(model.size());
        if (!cropbox_ || scale == 1.0f || n == 0) {
            if (optimizer.crop_damping_mask().is_valid())
                optimizer.set_crop_damping_mask({});
            return;
        }
        const auto means = model.get_means().contiguous();
        const auto scales = model.scaling_raw().contiguous();
        auto rejected = bool_rows(cropbox_view_reject_, n);
        lfs::core::Tensor no_roi_rows;
        lfs::training::roi_reject_mask(
            means, scales, deleted_rows(model),
            centres_in_box(camera.cam_position().to(lfs::core::Device::GPU).reshape({1, 3}), cropbox_->world_to_cropbox),
            roi_box(*cropbox_, cropbox_polygon_device_), rejected, no_roi_rows);
        optimizer.set_crop_damping_mask(rejected);
    }

    lfs::Status Trainer::crop_to_training_cropbox() {
        refresh_cropbox_snapshot();
        if (!cropbox_ || !strategy_) {
            LOG_WARN("--crop: the training model has no active crop box or polygon, nothing is removed");
            return {};
        }
        // Removing rows rebuilds each per-splat buffer beside the old one; a
        // model grown to the VRAM limit needs the idle rasterizer memory back.
        training_session_ops().resize_arena("B3 crop", true);
        lfs::core::Tensor::trim_memory_pool();
        std::unique_lock render_lock(render_mutex_);
        std::unique_lock model_lock(model_access_mutex_);
        waitForModelReaders();
        auto& model = strategy_->get_model();
        if (model.size() == 0)
            return {};
        const auto before = model.visible_count();
        const auto outside = training_cropbox_crop_mask(model, *cropbox_);
        LFS_ASSERT_MSG(outside && outside->numel() == model.size(), "crop selection must cover every splat");
        // Removed through the strategy so the optimizer state shrinks with the model and the project stays resumable.
        if (outside->sum_scalar() > 0) {
            strategy_->remove_gaussians(*outside);
            // Compaction may replace renderer-shareable tensors with ordinary
            // allocations. Restore them while the model and renderer are locked.
            if (auto storage = lfs::from_legacy_expected(
                    ensureModelTensorAllocatorStorage(model, "crop at training completion"),
                    lfs::LegacyErrorContext{
                        .code = lfs::ErrorCode::Internal,
                        .domain = lfs::ErrorDomain::Training,
                        .operation = "restore model storage after training ROI crop",
                        .source = LFS_SOURCE_SITE_CURRENT(),
                    });
                !storage) {
                return lfs::Status::failure(std::move(storage).error());
            }
            // MCMC only marks the rows deleted; the scene's live count reads the cached deleted count.
            strategy_->get_model().refresh_deleted_count();
            syncTrainingSceneTopology(scene_, strategy_->get_model());
        }
        // MCMC soft-deletes removed splats, so count the live ones.
        LOG_INFO("Cropped the trained model to its crop {}: {} of {} splats kept",
                 cropbox_->is_polygon() ? "polygon" : "box", strategy_->get_model().visible_count(), before);
        return {};
    }

    lfs::Status Trainer::fit_model_inside_skybox(const int terminal_iteration) {
        if (!strategy_ || !skybox_ || !skybox_active()) {
            return {};
        }
        publish_skybox_snapshot();
        const auto snap = skybox_snapshot();
        if (!snap || !lfs::core::skybox_snapshot_is_non_black(*snap)) {
            return {};
        }

        training_session_ops().resize_arena("skybox fit", true);
        lfs::core::Tensor::trim_memory_pool();
        std::unique_lock render_lock(render_mutex_);
        std::unique_lock model_lock(model_access_mutex_);
        waitForModelReaders();

        auto& model = strategy_->get_model();
        if (model.size() == 0) {
            return {};
        }
        if (terminal_iteration > 0) {
            settle_model();
            const bool sky_planarity_gated =
                lidar_priors_active_ && lidar_priors_ && lidar_priors_->has_support_shell();
            enforce_model_elongation(
                model, &strategy_->get_optimizer(),
                params_.optimization.max_elongation_ratio,
                nonplanar_min_thickness_ratio(
                    params_.optimization.max_elongation_ratio,
                    params_.optimization.max_flatness_ratio,
                    sky_planarity_gated),
                sky_planarity_gated ? &lidar_priors_->masks().planar_surfel : nullptr,
                sky_planarity_gated);
            if (auto* votes = skybox_ ? &skybox_->sky_votes() : nullptr;
                lidar_priors_active_ && votes && !skybox_->is_closed_black() && votes->views >= 16 &&
                votes->vis.is_valid() && votes->vis.numel() == static_cast<size_t>(model.size())) {
                const size_t sky_killed = skybox_->suppress_sky_floaters(
                    model.means(), model.sh0(), model.opacity_raw(),
                    votes->vis, votes->sky, votes->fg,
                    sky_capture_center_, /*min_vis=*/3, /*min_sky_ratio=*/0.85f, /*far_uncond_radius=*/0.0f);
                if (sky_killed > 0) {
                    LOG_INFO("Final sky floater multi-view prune: suppressed {} splats ({} views)",
                             sky_killed, votes->views);
                }
                votes->views = 0;
            }
        }

        const auto nonfinite = lfs::core::skybox_nonfinite_mask(model);
        const size_t before_nonfinite = model.visible_count();
        const size_t nonfinite_count = nonfinite.is_valid() ? nonfinite.count_nonzero() : 0;
        if (nonfinite_count > 0 && nonfinite_count < before_nonfinite) {
            strategy_->remove_gaussians(nonfinite);
            if (auto storage = lfs::from_legacy_expected(
                    ensureModelTensorAllocatorStorage(model, "skybox non-finite prune at training completion"),
                    lfs::LegacyErrorContext{
                        .code = lfs::ErrorCode::Internal,
                        .domain = lfs::ErrorDomain::Training,
                        .operation = "restore model storage after skybox non-finite pruning",
                        .source = LFS_SOURCE_SITE_CURRENT(),
                    });
                !storage) {
                return lfs::Status::failure(std::move(storage).error());
            }
            model.refresh_deleted_count();
            syncTrainingSceneTopology(scene_, model);
        }

        // Fit far outliers inside the skybox shell sphere regardless of export_sky_shell so an
        // export toggle never mutates the trained model, and pin the bounds in the snapshot.
        const auto bounds = lfs::core::compute_skybox_shell_bounds(&model, export_shell_options(), snap.get());
        if (!bounds.valid()) {
            publish_skybox_snapshot();
            return {};
        }

        if (lfs::core::skybox_contraction_is_safe(model, bounds)) {
            const auto moved_mask = lfs::core::contract_splats_into_skybox(model, bounds);
            const size_t moved_count = moved_mask.is_valid() ? moved_mask.count_nonzero() : 0;
            if (moved_count > 0) {
                const auto moved_indices = moved_mask.nonzero().squeeze(-1);
                auto& optimizer = strategy_->get_optimizer();
                optimizer.reset_state_at_indices(ParamType::Means, moved_indices);
                optimizer.reset_state_at_indices(ParamType::Scaling, moved_indices);
                optimizer.reset_state_at_indices(ParamType::Rotation, moved_indices);
                recordParamsReady();
                LOG_INFO("Contracted {} distant splats into skybox sphere (radius={:.1f}, inner_cap={:.1f}): {} splats preserved",
                         moved_count, bounds.radius,
                         bounds.radius * lfs::core::kSkyboxContractionRadiusRatio,
                         model.visible_count());
            }
        } else {
            const auto outside = lfs::core::skybox_outside_mask(model, bounds);
            const size_t before = model.visible_count();
            const size_t outside_count = outside.is_valid() ? outside.count_nonzero() : 0;
            if (outside_count > 0 && outside_count < before) {
                strategy_->remove_gaussians(outside);
                if (auto storage = lfs::from_legacy_expected(
                        ensureModelTensorAllocatorStorage(model, "skybox prune at training completion"),
                        lfs::LegacyErrorContext{
                            .code = lfs::ErrorCode::Internal,
                            .domain = lfs::ErrorDomain::Training,
                            .operation = "restore model storage after skybox pruning",
                            .source = LFS_SOURCE_SITE_CURRENT(),
                        });
                    !storage) {
                    return lfs::Status::failure(std::move(storage).error());
                }
                model.refresh_deleted_count();
                syncTrainingSceneTopology(scene_, model);
                LOG_INFO("Pruned {} splats outside skybox sphere (radius={:.1f}): {} of {} splats kept",
                         outside_count, bounds.radius, model.visible_count(), before);
            }
        }
        publish_skybox_snapshot(bounds);
        return {};
    }

    void Trainer::clear_lidar_buffers() {
        lidar_depth_buffer_ = {};
        lidar_normal_buffer_ = {};
        lidar_normal_conf_buffer_ = {};
        lidar_fused_depth_buffer_ = {};
        lidar_fused_depth_weight_ = {};
        lidar_fused_normal_buffer_ = {};
        lidar_fused_normal_weight_ = {};
        normal_prior_depth_scalar_ = {};
        lidar_mono_depth_anchors_.clear();
        lidar_mono_depth_anchor_attempts_.clear();
        lidar_mono_depth_anchors_accepted_ = 0;
        lidar_mono_depth_anchors_rejected_ = 0;
        lidar_mono_normals_aligned_.reset();
        lidar_fg_mask_ = {};
        lidar_fg_bwd_mask_ = {};
        lidar_behind_porous_mask_ = {};
        lidar_solid_only_mask_ = {};
        lidar_solid_depth_buffer_ = {};
        lidar_band_depth_buffer_ = {};
        lidar_seal_depth_buffer_ = {};
        sfm_fg_seal_mask_ = {};
        sfm_fg_bwd_mask_ = {};
        sfm_seal_depth_buffer_ = {};
        if (skybox_)
            skybox_->sky_votes() = {};
        pending_void_means_.clear();
        pending_void_colors_.clear();
        pending_void_log_scales_.clear();
    }

    bool Trainer::lidar_surface_clamp_active(const int iter) const {
        if (!lidar_priors_active_)
            return false;
        const int total = std::max(1, get_total_iterations());
        const int clamp_end = std::max(1, (total * 12) / 100);
        return iter < clamp_end;
    }

    bool Trainer::lidar_depth_prior_active(const int iter) const {
        if (!lidar_priors_active_)
            return false;
        const int total = std::max(1, get_total_iterations());
        const int prior_end = std::max(1, (total * 45) / 100);
        return iter < prior_end;
    }

    bool Trainer::lidar_prior_step_due(const int iter) const {
        if (!lidar_depth_prior_active(iter))
            return false;
        if (pipelined_prior_step_hint_.has_value())
            return *pipelined_prior_step_hint_;
        return (iter % kLidarPriorStride == 0);
    }

    bool Trainer::lidar_depth_anchor_due(const int iter) const {
        if (!lidar_priors_active_ || params_.optimization.lidar_depth_late_floor <= 0.0f)
            return false;
        if (lidar_depth_prior_active(iter))
            return false;
        constexpr int kLidarLateAnchorStride = 8;
        return (iter % kLidarLateAnchorStride) == 0;
    }

    float Trainer::effective_lidar_flatness_ratio(const int iter, const float configured_ratio) const {
        if (lidar_priors_active_ && !lidar_surface_clamp_active(iter)) {
            return 0.0f;
        }
        return configured_ratio;
    }

    size_t Trainer::enforce_lidar_support_shell(
        const lfs::core::param::OptimizationParameters& step_params,
        const int iter,
        const bool readback_count) {
        if (!lidar_priors_active_ || !lidar_priors_ || !strategy_ ||
            step_params.geometry_frozen()) {
            return 0;
        }
        auto& model = strategy_->get_model();
        lfs::core::Tensor frozen_mask;
        if (model.has_frozen_ranges()) {
            frozen_mask = make_frozen_mask(model, static_cast<size_t>(model.size()),
                                           model.opacity_raw().device());
        }
        const bool surface_clamp = lidar_surface_clamp_active(iter);
        lfs::gpu_ops::LidarShell shell{
            .allow_distant_sky = !skybox_active() || !skybox_ || skybox_->is_closed_black(),
            .project_surface = surface_clamp,
            .floater_only = !surface_clamp,
            .max_flatness = effective_lidar_flatness_ratio(iter, step_params.max_flatness_ratio),
            .up = skybox_ ? skybox_->up_axis()
                          : cached_lidar_up_axis_.value_or(std::array<float, 3>{0.0f, -1.0f, 0.0f})};
        bind_lidar_moments(strategy_->get_optimizer(), static_cast<size_t>(model.size()), shell);
        const size_t killed = lidar_priors_->ops().enforce_shell(
            lidar_priors_->state(), model.means(), model.opacity_raw(), model.scaling_raw(), model.rotation_raw(),
            frozen_mask, model.deleted(), shell, readback_count);
        const auto& masks = lidar_priors_->masks();
        strategy_->set_raw_support_mask(masks.raw_support);
        strategy_->set_flat_class_mask(masks.flat_class);
        strategy_->set_planar_surfel_mask(masks.planar_surfel);
        return killed;
    }

    void Trainer::initialize_lidar_priors(const bool want_depth_priors, const bool want_normal_priors) {
        lidar_priors_active_ = false;
        lidar_priors_.reset();
        if (!params_.optimization.use_lidar_priors || (!want_depth_priors && !want_normal_priors)) {
            return;
        }

        std::shared_ptr<lfs::core::PointCloud> lidar_cloud =
            scene_ ? scene_->getInitialPointCloud() : nullptr;
        if ((!lidar_cloud || lidar_cloud->size() == 0) && scene_) {
            if (auto loaded = loadInitialPointCloud(params_, scene_->getTrainingDataOrigin());
                loaded && *loaded && (*loaded)->size() > 0) {
                lidar_cloud = std::move(*loaded);
            }
        }
        if (!lidar_cloud || lidar_cloud->size() == 0) {
            LOG_WARN("use_lidar_priors enabled but no seed point cloud is available; falling back to sidecar priors");
            return;
        }

        auto priors = LidarPriors::create(lidar_cloud->means, lidar_cloud->normals, lidar_cloud->reflectivity,
                                          {.native_lens_domain = !params_.optimization.gut});
        if (!priors) {
            LOG_WARN("Failed to initialize LiDAR priors from seed point cloud; falling back to sidecar priors");
            return;
        }
        if (train_dataset_) {
            static_cast<void>(priors->ops().set_camera_corridor(
                priors->state(), train_dataset_->get_cameras(),
                /*safety_fraction=*/0.70f,
                /*max_radius=*/0.80f,
                /*min_lidar_distance=*/0.25f,
                /*dedup_spacing=*/0.10f));
            if (params_.optimization.lidar_solid_field) {
                static_cast<void>(priors->ops().build_solid_field(
                    priors->state(), train_dataset_->get_cameras(), /*max_views=*/160, /*max_dim=*/960));
            }
        }

        lidar_priors_ = std::move(priors);
        lidar_priors_active_ = true;
        last_freespace_sweep_iter_ = 0;
        normal_prior_flip_yz_ = false;
        normal_prior_world_space_ = false;
        normal_prior_srgb_ = false;
        normal_prior_world_rotation_ = {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
        normal_prior_usable_ = true;
        LOG_INFO("LiDAR GPU priors enabled ({} surfels, oriented_normals={}; depth_w={}, normal_w={}, flat_ratio={})",
                 lidar_priors_->info().points,
                 lidar_priors_->info().oriented_normals,
                 params_.optimization.depth_loss_weight,
                 params_.optimization.normal_loss_weight,
                 params_.optimization.max_flatness_ratio);

        // Optional visual-only Zone-B landmarks sidecar (sparse/0/points3D_visual.ply):
        // never enters the measured LiDAR shell/solid/depth/normal buffers.
        const auto visual_ply_path = params_.dataset.data_path / "sparse" / "0" / "points3D_visual.ply";
        std::error_code vis_ec;
        if (!lfs::core::native_fs::is_regular_file(visual_ply_path, vis_ec)) {
            return;
        }
        auto vis_res = lfs::io::load_ply_point_cloud(visual_ply_path);
        if (!vis_res || !vis_res->means.is_valid() || vis_res->means.ndim() != 2 ||
            vis_res->means.shape()[1] != 3 || vis_res->means.shape()[0] == 0) {
            return;
        }

        const auto& vis_pc = *vis_res;
        auto vis_means_cpu = vis_pc.means.to(lfs::core::DataType::Float32).cpu().contiguous();
        const glm::vec3 origin = scene_ ? scene_->getTrainingDataOrigin() : glm::vec3(0.0f);
        if (origin.x != 0.0f || origin.y != 0.0f || origin.z != 0.0f) {
            float* mp = vis_means_cpu.ptr<float>();
            for (size_t k = 0; k < vis_means_cpu.shape()[0]; ++k) {
                mp[k * 3 + 0] -= origin.x;
                mp[k * 3 + 1] -= origin.y;
                mp[k * 3 + 2] -= origin.z;
            }
        }
        const size_t raw_vn = vis_means_cpu.shape()[0];
        const float* raw_mp = vis_means_cpu.ptr<float>();
        std::vector<float> raw_colors(raw_vn * 3, 0.5f);
        if (vis_pc.colors.is_valid() && vis_pc.colors.shape()[0] == raw_vn && vis_pc.colors.shape()[1] == 3) {
            auto vc_cpu = vis_pc.colors.cpu().contiguous();
            if (vc_cpu.dtype() == lfs::core::DataType::UInt8) {
                const uint8_t* cp = vc_cpu.ptr<uint8_t>();
                for (size_t k = 0; k < raw_vn * 3; ++k)
                    raw_colors[k] = static_cast<float>(cp[k]) / 255.0f;
            } else if (vc_cpu.dtype() == lfs::core::DataType::Float32) {
                const float* cp = vc_cpu.ptr<float>();
                for (size_t k = 0; k < raw_vn * 3; ++k)
                    raw_colors[k] = std::clamp(cp[k], 0.0f, 1.0f);
            }
        }

        // Filter sky-triangulated visual landmarks before uploading Zone-B support or seeding splats
        // so bright cloud/sky landmarks never become exempt floating white sky blobs above roofs.
        std::vector<float> v_means;
        std::vector<float> v_colors;
        v_means.reserve(raw_vn * 3);
        v_colors.reserve(raw_vn * 3);
        size_t sky_vis_dropped = 0;
        const bool filter_sky_vis = skybox_ && !skybox_->is_closed_black();
        const float min_sky_dist = std::max(18.0f, 1.2f * sky_capture_radius_);
        for (size_t k = 0; k < raw_vn; ++k) {
            if (filter_sky_vis &&
                skybox_->is_sky_prior_point(&raw_mp[k * 3], &raw_colors[k * 3], sky_capture_center_, min_sky_dist)) {
                ++sky_vis_dropped;
                continue;
            }
            v_means.push_back(raw_mp[k * 3 + 0]);
            v_means.push_back(raw_mp[k * 3 + 1]);
            v_means.push_back(raw_mp[k * 3 + 2]);
            v_colors.push_back(raw_colors[k * 3 + 0]);
            v_colors.push_back(raw_colors[k * 3 + 1]);
            v_colors.push_back(raw_colors[k * 3 + 2]);
        }
        const size_t vn = v_means.size() / 3;
        if (sky_vis_dropped > 0) {
            LOG_INFO("Filtered {} / {} sky-triangulated visual Zone-B landmarks", sky_vis_dropped, raw_vn);
        }
        if (vn == 0) {
            return;
        }
        const auto filtered_vis_means = lfs::core::Tensor::from_vector(v_means, {vn, 3}, lfs::core::Device::CPU);
        static_cast<void>(lidar_priors_->ops().add_visual_support(lidar_priors_->state(), filtered_vis_means));
        if (params_.resume_checkpoint.has_value() || params_.resume_project.has_value() || !strategy_) {
            return;
        }
        std::vector<std::array<float, 3>> cam_pts;
        if (train_dataset_) {
            const auto& cams = train_dataset_->get_cameras();
            const size_t step = std::max<size_t>(1, cams.size() / 64);
            for (size_t ci = 0; ci < cams.size(); ci += step) {
                const auto cpos = cams[ci]->cam_position().cpu().contiguous();
                if (cpos.numel() >= 3) {
                    const float* p = cpos.ptr<float>();
                    cam_pts.push_back({p[0], p[1], p[2]});
                }
            }
        }
        std::vector<float> v_log_scales(vn, std::log(0.10f));
        for (size_t k = 0; k < vn; ++k) {
            float best_d2 = cam_pts.empty() ? 400.0f : std::numeric_limits<float>::max();
            for (const auto& cc : cam_pts) {
                const float dx = v_means[k * 3 + 0] - cc[0];
                const float dy = v_means[k * 3 + 1] - cc[1];
                const float dz = v_means[k * 3 + 2] - cc[2];
                best_d2 = std::min(best_d2, dx * dx + dy * dy + dz * dz);
            }
            const float d = std::sqrt(std::max(best_d2, 1.0f));
            v_log_scales[k] = std::log(std::clamp(0.0050f * d, 0.04f, 1.50f));
        }
        const size_t added = strategy_->append_external_zone_b_seeds(v_means, v_colors, v_log_scales);
        LOG_INFO("Loaded {} visual Zone-B sidecar landmarks from '{}' ({} added to model)",
                 vn, lfs::core::path_to_utf8(visual_ply_path), added);
    }

    bool Trainer::cropbox_contains_camera(const lfs::core::Camera& camera) const {
        if (!cropbox_)
            return false;
        const auto& R = camera.R();
        const auto& T = camera.T();
        if (!R.is_valid() || !T.is_valid() || R.device() != lfs::core::Device::CPU ||
            T.device() != lfs::core::Device::CPU || R.numel() < 9 || T.numel() < 3)
            return false;
        const auto r = R.contiguous().to_vector();
        const auto t = T.contiguous().to_vector();
        // World-to-camera [R | t]: the camera sits at -R^T t.
        const glm::vec3 centre(-(r[0] * t[0] + r[3] * t[1] + r[6] * t[2]),
                               -(r[1] * t[0] + r[4] * t[1] + r[7] * t[2]),
                               -(r[2] * t[0] + r[5] * t[1] + r[8] * t[2]));
        return training_crop_region_contains(*cropbox_, glm::vec3(cropbox_->world_to_cropbox * glm::vec4(centre, 1.0f)));
    }

    void Trainer::install_cropbox_score_damping(
        lfs::core::SplatData& model,
        AdamOptimizer& optimizer) {
        const float scale = params_.optimization.cropbox_lr_scale;
        const float growth_inside = params_.optimization.cropbox_growth_inside;
        optimizer.set_cropbox_lr_scale(scale);
        const size_t n = static_cast<size_t>(model.size());
        if (!cropbox_ || n == 0 || !train_dataset_) {
            optimizer.set_crop_score_mask({});
            optimizer.set_crop_roi_rows({}, growth_inside);
            return;
        }
        // Up to 256 evenly spaced training cameras bound the per-splat test.
        constexpr size_t kMaxCameras = 256;
        const auto& cameras = train_dataset_->get_cameras();
        const size_t stride = std::max<size_t>(1, (cameras.size() + kMaxCameras - 1) / kMaxCameras);
        std::vector<lfs::core::Tensor> centres;
        centres.reserve(std::min(cameras.size(), kMaxCameras));
        for (size_t i = 0; i < cameras.size(); i += stride)
            centres.push_back(cameras[i]->cam_position().to(lfs::core::Device::GPU).reshape({1, 3}));
        if (centres.empty()) {
            optimizer.set_crop_score_mask({});
            optimizer.set_crop_roi_rows({}, growth_inside);
            return;
        }
        cropbox_camera_centres_ = centres_in_box(lfs::core::Tensor::cat(centres, 0), cropbox_->world_to_cropbox);
        const auto means = model.get_means().contiguous();
        const auto scales = model.scaling_raw().contiguous();
        auto rejected = bool_rows(cropbox_score_reject_, n);
        auto in_roi = bool_rows(cropbox_roi_rows_, n);
        lfs::training::roi_reject_mask(means, scales, deleted_rows(model), cropbox_camera_centres_,
                                       roi_box(*cropbox_, cropbox_polygon_device_), rejected, in_roi);
        optimizer.set_crop_score_mask(scale == 1.0f ? lfs::core::Tensor{} : rejected);
        optimizer.set_crop_roi_rows(growth_inside > 0.0f ? in_roi : lfs::core::Tensor{}, growth_inside);
    }

    struct Trainer::HoldoutAppearanceCache {
        std::mutex mutex;
        std::optional<HoldoutAppearanceIndex> index;
        struct PhotoExposure {
            int photo_uid;
            double ev;
        };
        std::unordered_map<int, PhotoExposure> training_exif;
        std::unordered_map<int, int> view_to_ppisp_uid;
        const PPISP* model = nullptr;
        int model_frames = 0;
        std::map<int, ExposureFit> fits;
        int64_t fitted_step = -1;

        void build(const Trainer& trainer) {
            model = trainer.ppisp_.get();
            model_frames = model->num_frames();
            training_exif.clear();
            view_to_ppisp_uid.clear();
            fits.clear();
            fitted_step = -1;
            std::vector<HoldoutAppearanceFrame> frames;
            const auto add = [&](const auto& dataset, bool training) {
                if (!dataset)
                    return;
                for (const auto& camera : dataset->get_cameras()) {
                    const int fuid = training ? trainer.ppisp_frame_uid(*camera) : camera->uid();
                    if (training && (!model->is_known_frame(fuid) ||
                                     model->camera_for_frame(fuid) != camera->camera_id()))
                        continue;
                    const auto exif = trainer.photograph_exif(*camera);
                    frames.push_back({camera.get(), training, exif});
                    if (training) {
                        view_to_ppisp_uid.emplace(camera->uid(), fuid);
                        if (exif.complete_exposure)
                            training_exif.emplace(fuid, PhotoExposure{camera->photograph_uid(), *exif.exposure_ev});
                    }
                }
            };
            add(trainer.train_dataset_, true);
            add(trainer.val_dataset_, false);
            index.emplace(frames);
            if (trainer.params_.optimization.bg_mode == lfs::core::param::BackgroundMode::Skysphere &&
                trainer.params_.optimization.use_exposure_correction &&
                model->num_cameras() == model->num_frames()) {
                index->add_pose_neighbors(frames, trainer.sky_capture_radius_);
            }
        }

        void fit(const PPISP& ppisp, float seed_mean) {
            fits.clear();
            // A photograph expanded into several pinhole views contributes once.
            struct Photograph {
                double exif = 0, learned_sum = 0;
                int views = 0;
            };
            std::map<std::pair<int, int>, Photograph> photos;
            for (const auto& [uid, learned] : ppisp.frame_exposures_by_uid()) {
                const auto tag = training_exif.find(uid);
                if (tag == training_exif.end() || !std::isfinite(learned))
                    continue;
                auto& photo = photos[{ppisp.camera_for_frame(uid), tag->second.photo_uid}];
                photo.exif = tag->second.ev;
                photo.learned_sum += learned;
                ++photo.views;
            }
            for (const auto& [key, photo] : photos) {
                const double learned = photo.learned_sum / photo.views;
                fits[key.first].add(photo.exif, learned);
                LOG_DEBUG("PPISP training photograph camera={} uid={} exif_ev={:.12g} learned_ev={:.12g} seed_mean={:.9g}",
                          key.first, key.second, photo.exif, learned, seed_mean);
            }
            for (const auto& [camera, fit] : fits) {
                const auto format = [](std::optional<double> v) { return v ? std::format("{:.6f}", *v) : "unavailable"; };
                LOG_INFO("Held-out exposure fit camera={} training_photos={} slope={} r_squared={}",
                         camera, fit.count, format(fit.slope()), format(fit.r_squared()));
            }
            fitted_step = ppisp.get_step();
        }

        std::pair<std::optional<HoldoutAppearanceSelection>, float> select(
            const Trainer& trainer, const core::Camera& camera, bool use_exif_exposure) {
            std::lock_guard lock(mutex);
            if (!index || model != trainer.ppisp_.get() || model_frames != trainer.ppisp_->num_frames())
                build(trainer);
            auto resolve_selection = [&](std::optional<HoldoutAppearanceSelection> sel)
                -> std::optional<HoldoutAppearanceSelection> {
                if (!sel)
                    return std::nullopt;
                if (const auto it = view_to_ppisp_uid.find(sel->left_uid); it != view_to_ppisp_uid.end())
                    sel->left_uid = it->second;
                if (const auto it = view_to_ppisp_uid.find(sel->right_uid); it != view_to_ppisp_uid.end())
                    sel->right_uid = it->second;
                return sel;
            };
            auto selection = resolve_selection(index->lookup(camera.uid()));
            if (selection && (!model->is_known_frame(selection->left_uid) || !model->is_known_frame(selection->right_uid))) {
                build(trainer);
                selection = resolve_selection(index->lookup(camera.uid()));
            }
            float delta = 0.0f;
            if (use_exif_exposure && trainer.ppisp_exif_exposure_mean_ && !training_exif.empty()) {
                if (fitted_step != trainer.ppisp_->get_step())
                    fit(*trainer.ppisp_, *trainer.ppisp_exif_exposure_mean_);
                const auto found = fits.find(camera.camera_id());
                if (selection && selection->exif_difference && found != fits.end()) {
                    if (const auto slope = found->second.slope())
                        delta = static_cast<float>(*slope * *selection->exif_difference);
                }
            }
            return {selection, delta};
        }
    };

    Trainer::Trainer(lfs::core::Scene& scene)
        : scene_(&scene) {
        LFS_ASSERT_MSG(scene.hasTrainingData(), "Scene has no cameras");
        project_uuid_ = lfs::core::generate_uuid_v4();
        project_snapshot_service_ =
            std::make_unique<TrainingSnapshotService>();

        const int device_count = lfs::core::gpu_device_count(lfs::core::default_gpu_backend());
        LFS_ASSERT_MSG(device_count > 0, "The selected GPU backend is not available - aborting");
        createGpuResources();

        // One-lock: bind Scene live-model readers to this trainer's step-boundary
        // mutex for the lifetime of the trainer. TrainerManager::setTrainer also
        // wires this; constructor covers every Trainer(Scene) path.
        scene.setLiveModelMutex(&render_mutex_);

        LOG_DEBUG("Trainer constructed from Scene with {} cameras", scene.getAllCameras().size());
    }

    void Trainer::createGpuResources() {
        using namespace lfs::core;
        const GpuBackend backend = default_gpu_backend();
        training_ops_ = &training_ops(backend);
        callback_queue_ = std::make_unique<TensorWorkQueue>(backend);
        // Preserve legacy-default ordering for cold uploads and readbacks.
        training_queue_ = std::make_unique<TensorWorkQueue>(backend, TensorWorkQueue::Mode::LegacyOrdered);
        metrics_queue_ = std::make_unique<TensorWorkQueue>(backend);
        PerfBenchCollector::name_queues(*training_queue_, *callback_queue_, *metrics_queue_);
        createSyncPrimitives();
        PerfBenchCollector::instance().set_timing_queue(*training_queue_);
    }

    bool Trainer::hasCompletedFirstTrainingStep() const noexcept {
        auto state = first_training_step_.load(std::memory_order_acquire);
        if (state == FirstTrainingStep::Complete)
            return true;
        try {
            if (state != FirstTrainingStep::Recorded || !first_training_step_fence_ || !first_training_step_fence_->ready())
                return false;
        } catch (const std::exception& e) {
            LOG_WARN("First training step query failed: {}", e.what());
            return false;
        }
        return first_training_step_.compare_exchange_strong(
                   state, FirstTrainingStep::Complete,
                   std::memory_order_acq_rel, std::memory_order_acquire) ||
               state == FirstTrainingStep::Complete;
    }

    void Trainer::createSyncPrimitives() {
        const auto backend = lfs::core::default_gpu_backend();
        first_training_step_fence_ = std::make_unique<lfs::core::TensorFence>(backend);
        params_ready_event_ = std::make_unique<lfs::core::TensorFence>(backend);
        for (auto& event : reader_done_events_)
            event = std::make_unique<lfs::core::TensorFence>(backend);
    }

    void Trainer::destroySyncPrimitives() {
        std::lock_guard<std::mutex> lock(stream_sync_mutex_);
        params_ready_recorded_ = false;
        reader_done_pending_ = 0;
        viewer_release_semaphore_ = nullptr;
        resetFirstTrainingStep();
        first_training_step_fence_.reset();
        params_ready_event_.reset();
        for (auto& event : reader_done_events_)
            event.reset();
        for (auto& slot : loss_slots_) {
            slot.readback = lfs::core::TensorReadback{};
            slot.in_flight = false;
        }
        orphaned_sidecar_events_.clear();
    }

    void Trainer::submitLossReadback(const lfs::core::Tensor& total_loss, int iter,
                                     const lfs::core::Tensor& region_weight) {
        LossReadbackSlot& slot = loss_slots_[loss_slot_head_];
        if (slot.in_flight) {
            // Ring full: the GPU is LOSS_RING submit intervals behind —
            // explicit backpressure instead of silently dropping the sample.
            // The caller harvests right before submitting, so this slot's
            // value was already consumed once the transfer completes.
            try {
                slot.readback.wait(std::as_writable_bytes(std::span{slot.value.data(), slot.value_count}));
            } catch (...) {
                discard_loss_readback(slot, "wait");
                return;
            }
            slot.in_flight = false;
        }
        // With a crop box, the region's pixel weight follows the loss: below one, the view
        // missed the box and its region loss is not reported.
        const bool reports_region = region_weight.is_valid();
        try {
            slot.readback.enqueue(reports_region
                                      ? lfs::core::Tensor::cat({total_loss.reshape({1}), region_weight.reshape({1})}, 0)
                                      : total_loss);
        } catch (...) {
            discard_loss_readback(slot, "enqueue");
            return;
        }
        slot.value_count = reports_region ? 2 : 1;
        slot.value[1] = 1.0f;
        slot.iter = iter;
        slot.temporal = currentTemporalSample();
        slot.in_flight = true;
        loss_slot_head_ = (loss_slot_head_ + 1) % LOSS_RING;
    }

    std::expected<void, std::string> Trainer::harvestLossReadbacks(bool drain, bool in_controller_phase) {
        for (size_t i = 0; i < LOSS_RING; ++i) {
            LossReadbackSlot& slot = loss_slots_[(loss_slot_head_ + i) % LOSS_RING];
            if (!slot.in_flight) {
                continue;
            }
            if (drain) {
                try {
                    slot.readback.wait(std::as_writable_bytes(std::span{slot.value.data(), slot.value_count}));
                } catch (...) {
                    discard_loss_readback(slot, "drain");
                    continue;
                }
            } else {
                try {
                    if (!slot.readback.poll(std::as_writable_bytes(std::span{slot.value.data(), slot.value_count})))
                        break;
                } catch (...) {
                    discard_loss_readback(slot, "poll");
                    continue;
                }
            }
            slot.in_flight = false;

            // The view missed the crop box: its region loss says nothing, keep the last value.
            if (slot.value[1] < 1.0f)
                continue;
            const float loss_value = slot.value[0];
            if (std::isnan(loss_value) || std::isinf(loss_value)) {
                return std::unexpected(std::format("NaN/Inf loss at iteration {}", slot.iter));
            }

            current_loss_ = loss_value;
            if (progress_) {
                const bool slot_controller_phase =
                    in_controller_phase &&
                    (!drain ||
                     slot.iter >=
                         lfs::core::param::SchedulePolicy(params_.optimization).ppisp_controller_start);
                progress_->update(
                    slot.iter,
                    loss_value,
                    static_cast<int>(reported_gaussian_count(strategy_->get_model())),
                    get_progress_phase(slot.iter, slot_controller_phase));
            }
            lfs::core::events::state::TrainingProgress{
                .iteration = slot.iter,
                .loss = loss_value,
                .num_gaussians = static_cast<int>(reported_gaussian_count(strategy_->get_model())),
                .is_refining = strategy_->is_refining(slot.iter),
                .temporal = slot.temporal}
                .emit();
        }
        return {};
    }

    std::optional<lfs::Error> Trainer::check_invisible_iteration(const int iter) {
        ++invisible_iteration_streak_;
        if (invisible_iteration_streak_ != 1 &&
            invisible_iteration_streak_ < INVISIBLE_ITERATION_LIMIT) {
            return std::nullopt;
        }
        const auto& model = strategy_->get_model();
        if (const auto parameter = first_non_finite_parameter(model)) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Internal,
                .domain = lfs::ErrorDomain::Training,
                .user_message = std::format("Model parameters became NaN/Inf at iteration {}", iter),
                .detail = std::format("Parameter '{}' of the {}-primitive model holds NaN/Inf at "
                                      "iteration {}; nothing is visible to train",
                                      *parameter, model.size(), iter),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        if (invisible_iteration_streak_ >= INVISIBLE_ITERATION_LIMIT) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Internal,
                .domain = lfs::ErrorDomain::Training,
                .user_message = std::format("No primitive was visible for {} iterations", invisible_iteration_streak_),
                .detail = std::format("None of the {} primitives was visible from any camera for {} "
                                      "consecutive iterations up to iteration {}; the model degenerated",
                                      model.size(), invisible_iteration_streak_, iter),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        return std::nullopt;
    }

    std::uint64_t Trainer::beginModelRead(lfs::core::TensorExecutionTarget reader_queue) {
        std::lock_guard<std::mutex> lock(stream_sync_mutex_);
        if (params_ready_event_ && params_ready_recorded_) {
            params_ready_event_->wait_on(reader_queue);
        }
        return params_ready_revision_;
    }

    void Trainer::endModelRead(lfs::core::TensorExecutionTarget reader_queue) {
        std::lock_guard<std::mutex> lock(stream_sync_mutex_);
        auto& slot = reader_done_events_[reader_done_head_];
        if (!slot) {
            return;
        }
        const uint32_t bit = 1u << reader_done_head_;
        if (reader_done_pending_ & bit) {
            // Ring full: the slot's previous record hasn't been consumed by a
            // step yet. Drain it host-side before reuse — re-recording would
            // drop the older reader's edge.
            slot->wait();
        }
        slot->record(reader_queue);
        reader_done_pending_ |= bit;
        reader_done_head_ = (reader_done_head_ + 1) % READER_DONE_RING;
    }

    void Trainer::setViewerReleaseFence(void* device, lfs::core::VulkanTimelinePoint point) {
        std::lock_guard<std::mutex> lock(stream_sync_mutex_);
        if (viewer_release_semaphore_ == point.semaphore) {
            return;
        }
        training_queue_->set_consumer_timeline(device, point);
        viewer_release_semaphore_ = point.semaphore;
        viewer_borrow_waited_ = 0;
        // A new fence is a fresh timeline starting at 0 — a borrow value from
        // the previous timeline would make the trainer wait a value the new
        // semaphore never reaches.
        viewer_borrow_value_.store(0, std::memory_order_release);
    }

    Trainer::ExportableDensifyBarrierBegin Trainer::beginExportableDensifyBarrier() {
        if (exportable_densify_barrier_depth_ > 0) {
            ++exportable_densify_barrier_depth_;
            return ExportableDensifyBarrierBegin::Acquired;
        }
        if (!exportable_densify_barrier_begin_) {
            return ExportableDensifyBarrierBegin::NotInstalled;
        }
        if (!exportable_densify_barrier_begin_()) {
            return ExportableDensifyBarrierBegin::Failed;
        }
        exportable_densify_barrier_depth_ = 1;
        return ExportableDensifyBarrierBegin::Acquired;
    }

    bool Trainer::endExportableDensifyBarrier() {
        if (exportable_densify_barrier_depth_ <= 0) {
            return true;
        }
        --exportable_densify_barrier_depth_;
        if (exportable_densify_barrier_depth_ > 0) {
            return true;
        }
        if (exportable_densify_barrier_end_ && !exportable_densify_barrier_end_()) {
            LOG_ERROR("Failed to end exportable densify barrier; stopping training");
            request_stop();
            return false;
        }
        return true;
    }

    void Trainer::publishViewerBorrow(uint64_t value) {
        // Monotonic: prompt per-submit publishes and the frame-scope publisher
        // may interleave; never regress to an older value.
        uint64_t current = viewer_borrow_value_.load(std::memory_order_relaxed);
        while (current < value &&
               !viewer_borrow_value_.compare_exchange_weak(
                   current, value, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }

    void Trainer::settle_model() {
        if (!strategy_) {
            return;
        }
        const lfs::core::TensorWorkQueue::Scope execution_scope(*training_queue_);
        auto& model = strategy_->get_model();
        if (popspa_optimizer_)
            popspa_optimizer_->flush_lazy_adam();
        const auto& opt = params_.optimization;
        fast_settle_lazy_adam(model, strategy_->get_optimizer(), opt.dc_reg, opt.sh_rest_reg, opt.use_lidar_priors);
        if (opt.use_lidar_priors)
            sanitize_model_live_rotations(model);
    }

    void Trainer::publish_settled_model() {
        if (!strategy_) {
            return;
        }
        const std::unique_lock model_lock(model_access_mutex_);
        waitForModelReaders();
        settle_model();
        recordParamsReady();
    }

    void Trainer::recordParamsReady() {
        if (scene_)
            scene_->invalidateBounds();
        std::lock_guard<std::mutex> lock(stream_sync_mutex_);
        if (!params_ready_event_) {
            return;
        }
        // The training queue uses legacy ordering, so the record is also ordered
        // after the legacy-stream rasterizer writes enqueued this step.
        training_queue_->record(*params_ready_event_);
        params_ready_recorded_ = true;
        ++params_ready_revision_;
    }

    void Trainer::waitForModelReaders() {
        std::lock_guard<std::mutex> lock(stream_sync_mutex_);
        if (reader_done_pending_ != 0) {
            for (size_t i = 0; i < READER_DONE_RING; ++i) {
                const uint32_t bit = 1u << i;
                if (!(reader_done_pending_ & bit)) {
                    continue;
                }
                training_queue_->wait_for(*reader_done_events_[i]);
                reader_done_pending_ &= ~bit;
            }
        }

        const uint64_t borrow = viewer_borrow_value_.load(std::memory_order_acquire);
        if (viewer_release_semaphore_ && borrow > viewer_borrow_waited_) {
            training_queue_->wait_timeline(borrow);
            viewer_borrow_waited_ = borrow;
        }
    }

    // Fits each camera's depth-prior alignment against the initial point
    // cloud once, so the supervision target is absolute and multi-view
    // consistent instead of chasing the current render.
    void Trainer::fitDepthAnchors(const size_t cameras_with_depth) {
        const GpuRange fit_range("depth_anchors/fit");
        const auto fit_start = std::chrono::steady_clock::now();
        const auto phase_ms = [](std::chrono::steady_clock::time_point start) {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - start)
                .count();
        };

        depth_anchors_.clear();
        depth_anchor_fit_attempted_ = false;
        const auto configured_depth_prior = depth_prior_from_mode(params_.optimization.depth_loss_mode);
        resolved_depth_prior_ = configured_depth_prior;
        const bool resumed = current_iteration_.load() > 0;
        std::optional<std::uint64_t> seed;
        {
            std::lock_guard lock(params_mutex_);
            seed = depth_anchor_seed_;
        }
        lfs::core::Tensor means;
        const char* geometry = "initial point cloud";
        if (!resumed) {
            means = strategy_->get_model().means();
            if (!means.is_valid() || means.numel() == 0) {
                LOG_WARN("Depth anchors: no initial point cloud available; depth supervision is disabled without anchors");
                return;
            }
            seed = computeAnchorSeedFingerprint(means);
        }

        // Prefer a precomputed sidecar (written by `preprocess` or a prior run);
        // fall back to fitting here and write it through so the next run is fast.
        // Anchors belong to photographs: a view's prior is resampled from its photograph's map, which the estimator
        // scaled as a whole, so a view takes its photograph's anchor. Fitting the photographs also keeps the sidecar
        // the one `preprocess` writes and a run without views reads.
        std::vector<lfs::core::CameraViewGroup> photographs;
        if (auto grouped = lfs::core::group_camera_views(train_dataset_->get_cameras(), scene_->getAllCameras())) {
            photographs = std::move(*grouped);
        } else {
            for (const auto& cam : train_dataset_->get_cameras())
                photographs.push_back({cam, {cam}});
        }
        std::vector<std::shared_ptr<lfs::core::Camera>> cameras;
        cameras.reserve(photographs.size());
        for (const auto& group : photographs)
            cameras.push_back(group.photograph);
        const auto sidecar = depthAnchorSidecarPath(cameras);

        DepthAnchorFingerprint fingerprint;
        double fingerprint_ms = 0.0;
        double source_ms = 0.0;
        const auto try_cached_anchors = [&]() -> std::optional<RawDepthAnchorMap> {
            LOG_INFO("Depth anchors: validating depth files for {} photographs", cameras.size());
            {
                const GpuRange fingerprint_range("depth_anchors/fingerprint");
                const auto start = std::chrono::steady_clock::now();
                fingerprint = computeAnchorFingerprint(
                    *seed, cameras, params_.dataset.resize_factor, params_.dataset.max_width,
                    [](std::size_t file, std::size_t total) {
                        if (file == 1 || file == total || file % 256 == 0)
                            LOG_INFO("Depth anchors: checking depth file {}/{}", file, total);
                    },
                    !params_.optimization.gut);
                fingerprint_ms += phase_ms(start);
            }
            const GpuRange read_range("depth_anchors/read_sidecar");
            const auto start = std::chrono::steady_clock::now();
            auto result = readDepthAnchorSidecar(sidecar, fingerprint);
            source_ms += phase_ms(start);
            if (!result) {
                LOG_INFO("Depth anchors: cache miss after {:.1f} ms fingerprinting ({})", fingerprint_ms, result.error());
                return std::nullopt;
            }
            return std::move(*result);
        };

        auto cached = seed ? try_cached_anchors() : std::nullopt;
        if (!cached && resumed) {
            const auto saved_seed = seed;
            const auto source = getParams();
            auto loaded = loadInitialPointCloud(source, scene_->getTrainingDataOrigin());
            if (loaded && *loaded && (*loaded)->means.is_valid() && (*loaded)->means.numel() > 0) {
                means = (*loaded)->means.to(lfs::core::DataType::Float32).contiguous();
                seed = computeAnchorSeedFingerprint(means);
                const auto& opt = source.optimization;
                const bool legacy_geometry_unverified =
                    !saved_seed &&
                    (opt.random || !source.add_splat_paths.empty() || !opt.noise_infill_mesh.empty() ||
                     (opt.max_cap > 0 && (*loaded)->size() > opt.max_cap));
                if ((saved_seed && seed != saved_seed) || legacy_geometry_unverified) {
                    geometry = "source point cloud";
                    LOG_WARN("Depth anchors: the original anchor geometry could not be verified; "
                             "using the source point cloud. A new fit can change depth supervision targets.");
                }
            } else {
                geometry = "restored model";
                means = strategy_->get_model().means();
                if (!means.is_valid() || means.numel() == 0) {
                    LOG_WARN("Depth anchors: no source point cloud or restored geometry available; "
                             "depth supervision is disabled without anchors");
                    return;
                }
                LOG_WARN("Depth anchors: initial point cloud unavailable ({}); using the restored model. "
                         "A new fit can change depth supervision targets.",
                         loaded ? "no points found" : lfs::format_for_developer(loaded.error()));
                seed = computeAnchorSeedFingerprint(means);
            }
            // An earlier resume may have written this sidecar before saving its checkpoint.
            if (seed != saved_seed)
                cached = try_cached_anchors();
        }

        RawDepthAnchorMap raw;
        if (cached) {
            raw = std::move(*cached);
            LOG_INFO("Depth anchors: loaded {} cached anchors from {}", raw.size(), lfs::core::path_to_utf8(sidecar));
        } else {
            LOG_INFO("Depth anchors: no matching readable sidecar; fitting against the {}", geometry);
            const auto compute_start = std::chrono::steady_clock::now();
            {
                const GpuRange compute_range("depth_anchors/compute");
                raw = computeRawDepthAnchors(
                    *training_ops_->geometry, means.to(lfs::core::Device::GPU), cameras, params_.dataset.resize_factor, params_.dataset.max_width,
                    [](std::size_t started, std::size_t total) {
                        if (started == 1 || started == total || started % 256 == 0)
                            LOG_INFO("Depth anchors: fitting photograph {}/{}", started, total);
                    },
                    !params_.optimization.gut);
            }
            source_ms = phase_ms(compute_start);
            if (!sidecar.empty() && !writeDepthAnchorSidecar(sidecar, raw, fingerprint)) {
                LOG_WARN("Depth anchors: failed to write sidecar {}", lfs::core::path_to_utf8(sidecar));
            }
        }
        {
            std::lock_guard lock(params_mutex_);
            depth_anchor_seed_ = seed;
        }
        depth_anchor_fit_attempted_ = true;
        LOG_INFO("Depth anchors: fingerprint {:.1f} ms, {} {:.1f} ms",
                 fingerprint_ms, cached ? "sidecar load" : "recompute", source_ms);

        lfs::core::push_gpu_range("depth_anchors/resolve");
        // Vote model type and scale sign once per source photograph (not once per split view UID)
        // so a 6-face panorama or 5-view fisheye photograph has the same vote weight as a pinhole.
        struct PhotoAnchorGroup {
            lfs::training::kernels::DepthAnchor anchor;
            std::vector<int> view_uids;
        };
        std::vector<PhotoAnchorGroup> photo_groups;
        photo_groups.reserve(photographs.size());
        size_t processed = 0;
        for (const auto& [photograph, drawn] : photographs) {
            const auto it = raw.find(depthAnchorCameraKey(*photograph));
            std::vector<int> uids;
            for (const auto& cam : drawn) {
                if (!cam || !cam->has_depth()) {
                    continue;
                }
                ++processed;
                if (it != raw.end()) {
                    uids.push_back(cam->uid());
                }
            }
            if (!uids.empty()) {
                photo_groups.push_back(PhotoAnchorGroup{it->second, std::move(uids)});
            }
        }

        DepthAnchorCandidateStats disparity_stats;
        DepthAnchorCandidateStats depth_stats;
        for (const auto& group : photo_groups) {
            disparity_stats.add(group.anchor.disparity);
            depth_stats.add(group.anchor.depth);
        }
        if (configured_depth_prior == lfs::training::kernels::DepthPriorType::Auto) {
            if (disparity_stats.count > 0 || depth_stats.count > 0) {
                resolved_depth_prior_ =
                    disparity_stats.abs_corr_sum >= depth_stats.abs_corr_sum
                        ? lfs::training::kernels::DepthPriorType::Disparity
                        : lfs::training::kernels::DepthPriorType::Depth;
                LOG_INFO("Depth anchors: auto resolved dataset prior as {} "
                         "(disparity: {} photographs, mean |corr| {:.3f}; depth: {} photographs, mean |corr| {:.3f})",
                         depth_prior_name(resolved_depth_prior_),
                         disparity_stats.count, disparity_stats.mean_abs_corr(),
                         depth_stats.count, depth_stats.mean_abs_corr());
            } else {
                resolved_depth_prior_ = lfs::training::kernels::DepthPriorType::Auto;
            }
        }

        size_t dropped_unusable = 0;
        size_t dropped_sign = 0;
        if (resolved_depth_prior_ != lfs::training::kernels::DepthPriorType::Auto) {
            size_t positive = 0;
            size_t negative = 0;
            for (const auto& group : photo_groups) {
                const auto* candidate = depth_anchor_candidate_for_prior(group.anchor, resolved_depth_prior_);
                if (candidate == nullptr || !candidate->valid) {
                    continue;
                }
                (candidate->scale > 0.0f ? positive : negative) += 1;
            }
            const bool filter_sign = positive != negative && (positive + negative) > 0;
            const bool keep_positive = positive > negative;

            for (auto& group : photo_groups) {
                const auto* candidate = depth_anchor_candidate_for_prior(group.anchor, resolved_depth_prior_);
                if (candidate == nullptr || !candidate->valid) {
                    dropped_unusable += group.view_uids.size();
                    continue;
                }
                if (filter_sign && ((candidate->scale > 0.0f) != keep_positive)) {
                    dropped_sign += group.view_uids.size();
                    continue;
                }
                select_depth_anchor_candidate(group.anchor, resolved_depth_prior_, *candidate);
                for (const int uid : group.view_uids) {
                    depth_anchors_[uid] = group.anchor;
                }
            }
            if (dropped_unusable > 0 || dropped_sign > 0) {
                LOG_INFO("Depth anchors: dropped {} anchors without a {} fit and {} sign-inconsistent fits",
                         dropped_unusable, depth_prior_name(resolved_depth_prior_), dropped_sign);
            }
        } else {
            depth_anchors_.clear();
        }

        size_t reliable_anchors = 0;
        double reliable_corr_sum = 0.0;
        for (const auto& entry : depth_anchors_) {
            const auto& anchor = entry.second;
            ++reliable_anchors;
            reliable_corr_sum += std::fabs(anchor.corr);
        }
        lfs::core::pop_gpu_range(); // depth_anchors/resolve

        const auto fit_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - fit_start)
                                .count();
        if (reliable_anchors > 0) {
            LOG_INFO("Depth anchors: {}/{} cameras aligned "
                     "(mean |corr| {:.3f}, {} ms)",
                     reliable_anchors, processed,
                     reliable_corr_sum / static_cast<double>(reliable_anchors), fit_ms);
        } else {
            LOG_WARN("Depth anchors: no camera could be aligned "
                     "({} cameras with depth); depth loss will be skipped for this anchored dataset",
                     cameras_with_depth);
        }
    }

    bool Trainer::fillCameraLossColors(
        const std::vector<std::shared_ptr<const lfs::core::Camera>>& cameras,
        std::vector<std::array<float, 3>>& colors) const {
        constexpr std::array<float, 3> UNSEEN{1.0f, 1.0f, 1.0f};
        colors.assign(cameras.size(), UNSEEN);

        const auto heatmap = getCameraLossHeatmap();
        if (!heatmap) {
            return true;
        }

        std::shared_lock lock(heatmap->snapshot_mutex);
        if (heatmap->published_colors.empty() || heatmap->published_valid.empty()) {
            return true;
        }

        for (size_t i = 0; i < cameras.size(); ++i) {
            const auto& camera = cameras[i];
            if (!camera) {
                continue;
            }

            const auto it = heatmap->photograph_to_entry.find(camera->photograph_uid());
            if (it == heatmap->photograph_to_entry.end()) {
                continue;
            }

            const size_t entry = it->second;
            if (entry >= heatmap->published_colors.size() ||
                entry >= heatmap->published_valid.size() ||
                !heatmap->published_valid[entry]) {
                continue;
            }

            colors[i] = heatmap->published_colors[entry];
        }

        return true;
    }

    std::uint64_t Trainer::cameraLossColorGeneration() const {
        const auto heatmap = getCameraLossHeatmap();
        if (!heatmap) {
            return 0;
        }
        std::shared_lock lock(heatmap->snapshot_mutex);
        return heatmap->published_generation;
    }

    std::expected<void, std::string> Trainer::initialize_camera_loss_heatmap(
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras) {
        setCameraLossHeatmap(nullptr);

        auto heatmap = std::make_shared<CameraLossHeatmapState>();
        heatmap->camera_uids.reserve(cameras.size());
        heatmap->uid_to_slot.reserve(cameras.size());

        for (const auto& camera : cameras) {
            if (!camera) {
                continue;
            }

            const int uid = camera->uid();
            if (heatmap->uid_to_slot.contains(uid)) {
                continue;
            }

            const size_t slot = heatmap->camera_uids.size();
            heatmap->camera_uids.push_back(uid);
            heatmap->uid_to_slot.emplace(uid, slot);
            const auto entry = heatmap->photograph_to_entry.try_emplace(
                camera->photograph_uid(), heatmap->photograph_to_entry.size());
            heatmap->slot_entry.push_back(entry.first->second);
        }

        if (heatmap->camera_uids.empty()) {
            return std::unexpected("No cameras available for loss heatmap");
        }

        const size_t slots = heatmap->camera_uids.size();
        if (training_ops_->training_image->camera_loss) {
            const std::vector<CameraLossRecord> unvisited(slots);
            const auto bytes = std::as_bytes(std::span(unvisited));
            heatmap->losses_cpu = lfs::core::Tensor::empty(
                {bytes.size()}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
            std::ranges::copy(bytes, static_cast<std::byte*>(heatmap->losses_cpu.data_ptr()));
        } else {
            heatmap->losses_cpu = lfs::core::Tensor::full({2, slots}, -1.0f, lfs::core::Device::CPU);
        }
        heatmap->losses_gpu = heatmap->losses_cpu.gpu();
        heatmap->published_colors.resize(heatmap->photograph_to_entry.size());
        heatmap->published_valid.assign(heatmap->photograph_to_entry.size(), 0u);
        heatmap->staging_colors.resize(heatmap->photograph_to_entry.size());
        heatmap->staging_valid.resize(heatmap->photograph_to_entry.size());

        try {
            heatmap->copy_queue = std::make_unique<lfs::core::TensorWorkQueue>(lfs::core::default_gpu_backend());
            heatmap->readback.prepare(heatmap->losses_gpu, heatmap->losses_cpu);
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Failed to create camera-loss queue: {}", e.what()));
        }

        setCameraLossHeatmap(std::move(heatmap));
        return {};
    }

    void Trainer::update_camera_loss_heatmap(const lfs::core::Camera& camera, const int iter,
                                             const lfs::core::Tensor& total_loss,
                                             const lfs::core::Tensor& image_loss,
                                             const lfs::core::Tensor& mask_penalty) {
        const auto heatmap = getCameraLossHeatmap();
        if (!heatmap)
            return;
        const auto slot = heatmap->uid_to_slot.find(camera.uid());
        if (slot == heatmap->uid_to_slot.end())
            return;

        const auto queue = lfs::core::TensorExecutionTarget::current();
        heatmap->losses_gpu.sync_to_stream(queue);
        const auto& image_ops = *training_ops_->training_image;
        const lfs::gpu_ops::CameraLossUpdate update{.slot = static_cast<int>(slot->second)};
        if (image_ops.camera_loss) {
            image_ops.camera_loss(total_loss, heatmap->outliers ? image_loss : lfs::core::Tensor{}, mask_penalty,
                                  heatmap->losses_gpu, update);
        } else {
            auto latest = heatmap->losses_gpu.slice(0, 0, 1).squeeze(0);
            auto average = heatmap->losses_gpu.slice(0, 1, 2).squeeze(0);
            image_ops.heatmap(total_loss, latest, average, update.slot, update.ema);
        }
        // Keep the tensor's producer metadata aligned with the kernel queue so
        // asynchronous readback waits only for that producer.
        heatmap->losses_gpu.set_stream(queue);
        heatmap->dirty = true;
        publish_camera_loss_heatmap(*heatmap, iter);
    }

    void Trainer::start_camera_outlier_detection(const std::span<const size_t> drawn_views) {
        const auto heatmap = getCameraLossHeatmap();
        if (!heatmap || !training_ops_->training_image->camera_loss)
            return;
        std::vector<CameraPoseMeta> cameras;
        std::vector<size_t> slots;
        std::map<std::chrono::local_days, int> days;
        const size_t count = drawn_views.empty() ? train_dataset_->size() : drawn_views.size();
        cameras.reserve(count);
        slots.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const auto* const camera = train_dataset_->get_camera(drawn_views.empty() ? i : drawn_views[i]);
            const auto slot = heatmap->uid_to_slot.find(camera->uid());
            if (slot == heatmap->uid_to_slot.end())
                continue;
            CameraPoseMeta meta;
            meta.uid = camera->uid();
            meta.photograph_uid = camera->photograph_uid();
            meta.image_name = camera->image_name();
            const auto rotation = camera->R().cpu().contiguous();
            const auto translation = camera->T().cpu().contiguous();
            if (rotation.numel() >= 9 && translation.numel() >= 3) {
                const float* const r = rotation.ptr<float>();
                const float* const t = translation.ptr<float>();
                for (size_t axis = 0; axis < 3; ++axis) {
                    meta.position[axis] = -(r[axis] * t[0] + r[3 + axis] * t[1] + r[6 + axis] * t[2]);
                    meta.forward[axis] = r[6 + axis];
                }
            }
            if (const auto day = capture_day(photograph_exif(*camera)))
                meta.capture_day_bucket = days.try_emplace(*day, static_cast<int>(days.size())).first->second;
            cameras.push_back(std::move(meta));
            slots.push_back(slot->second);
        }
        heatmap->outliers = std::make_unique<CameraOutlierDetector>(cameras);
        heatmap->outlier_slots = std::move(slots);
    }

    void Trainer::reset_camera_outlier_baseline(const int iter) {
        const auto heatmap = getCameraLossHeatmap();
        if (!heatmap || !heatmap->outliers)
            return;
        {
            const lfs::core::TensorWorkQueue::Scope execution_scope(*training_queue_);
            const auto queue = lfs::core::TensorExecutionTarget::current();
            heatmap->losses_gpu.sync_to_stream(queue);
            training_ops_->training_image->reset_camera_loss_trends(heatmap->losses_gpu);
            heatmap->losses_gpu.set_stream(queue);
        }
        heatmap->outliers->reset_baseline(static_cast<size_t>(std::max(0, iter)));
    }

    bool Trainer::camera_outlier_check_due(const CameraLossHeatmapState& heatmap, const size_t iter) const {
        // Later phases, sparsification and POPSpa, change the losses of all views.
        return heatmap.outliers && iter <= params_.optimization.iterations && heatmap.outliers->check_due(iter);
    }

    void Trainer::publish_camera_loss_snapshot(CameraLossHeatmapState& heatmap) {
        const auto losses_by_slot = camera_loss_records(heatmap.losses_cpu, heatmap.camera_uids.size());
        if (camera_outlier_check_due(heatmap, heatmap.snapshot_iter)) {
            std::vector<CameraLossSample> samples;
            samples.reserve(heatmap.outlier_slots.size());
            for (const size_t slot : heatmap.outlier_slots) {
                const auto& record = losses_by_slot[slot];
                samples.push_back({record.trend_fast, record.trend_slow, record.visits});
            }
            heatmap.outliers->evaluate(samples, heatmap.snapshot_iter);
        }

        // An entry's loss is the mean running loss of its slots that have one. The views of a photograph cover it
        // about evenly, so their mean stands for the whole photograph; any other camera keeps its own loss.
        const size_t count = heatmap.photograph_to_entry.size();
        std::vector<double> sums(count, 0.0);
        std::vector<int> terms(count, 0);
        for (size_t slot = 0; slot < heatmap.camera_uids.size(); ++slot) {
            const float loss = losses_by_slot[slot].ema;
            if (!std::isfinite(loss) || loss < 0.0f)
                continue;
            sums[heatmap.slot_entry[slot]] += loss;
            ++terms[heatmap.slot_entry[slot]];
        }
        std::vector<float> losses(count, -1.0f);
        for (size_t i = 0; i < count; ++i)
            if (terms[i] > 0)
                losses[i] = static_cast<float>(sums[i] / terms[i]);

        std::vector<std::uint8_t> outliers(count, 0u);
        if (heatmap.outliers) {
            const auto flags = heatmap.outliers->confirmed_outlier_flags();
            for (size_t i = 0; i < flags.size(); ++i) {
                if (flags[i] != 0u)
                    outliers[heatmap.slot_entry[heatmap.outlier_slots[i]]] = 1u;
            }
        }
        auto& colors = heatmap.staging_colors;
        auto& valid = heatmap.staging_valid;
        compute_robust_camera_loss_colors(losses, colors, valid, outliers);

        std::unique_lock lock(heatmap.snapshot_mutex);
        heatmap.published_colors.swap(colors);
        heatmap.published_valid.swap(valid);
        ++heatmap.published_generation;
    }

    lfs::core::PhotoExif Trainer::photograph_exif(const lfs::core::Camera& camera) const {
        if (const auto found = photograph_exif_.find(camera.photograph_uid()); found != photograph_exif_.end())
            return found->second;
        return read_photograph_exif(camera, params_.dataset.data_path);
    }

    std::vector<CaptureSession> Trainer::capture_sessions() const {
        const auto heatmap = getCameraLossHeatmap();
        const auto losses = heatmap ? heatmap->read_losses() : std::vector<CameraLossRecord>{};
        std::vector<SessionImage> images;
        const auto add = [&](const std::shared_ptr<CameraDataset>& dataset, const bool training) {
            if (!dataset)
                return;
            for (const auto& camera : dataset->get_cameras()) {
                const auto day = capture_day(photograph_exif(*camera));
                if (!day)
                    continue;
                std::optional<float> loss;
                if (training && heatmap) {
                    const auto slot = heatmap->uid_to_slot.find(camera->uid());
                    if (slot != heatmap->uid_to_slot.end() && losses[slot->second].latest >= 0.0f)
                        loss = losses[slot->second].latest;
                }
                images.push_back({*day, training, loss});
            }
        };
        add(train_dataset_, true);
        if (params_.optimization.holds_out_eval_images())
            add(val_dataset_, false);
        return rank_capture_sessions(images);
    }

    lfs::Status Trainer::write_capture_sessions_report() const {
        if (params_.dataset.output_path.empty())
            return {};
        return write_capture_sessions(params_.dataset.output_path / "sessions.tsv", capture_sessions());
    }

    void Trainer::publish_camera_loss_heatmap(CameraLossHeatmapState& heatmap, const int iter, const bool wait) {
        const auto finish_copy = [&] {
            heatmap.copy_in_flight = false;
            publish_camera_loss_snapshot(heatmap);
        };
        try {
            if (heatmap.copy_in_flight) {
                if (wait)
                    heatmap.readback.wait();
                else if (!heatmap.readback.poll())
                    return;
                finish_copy();
            }
            if (!heatmap.dirty)
                return;
            const auto step = static_cast<size_t>(std::max(0, iter));
            if (!wait && iter % CAMERA_LOSS_PUBLISH_INTERVAL != 0 && !camera_outlier_check_due(heatmap, step))
                return;
            heatmap.readback.enqueue(*heatmap.copy_queue);
            heatmap.copy_in_flight = true;
            heatmap.dirty = false;
            heatmap.snapshot_iter = step;
            if (wait) {
                heatmap.readback.wait();
                finish_copy();
            }
        } catch (const std::exception& e) {
            LOG_WARN("Camera-loss snapshot failed: {}", e.what());
            heatmap.readback = lfs::core::TensorReadback{};
            heatmap.readback.prepare(heatmap.losses_gpu, heatmap.losses_cpu);
            heatmap.copy_in_flight = false;
            heatmap.dirty = true;
        }
    }

    namespace {
        bool has_native_lens(const std::vector<std::shared_ptr<core::Camera>>& cameras) {
            return std::ranges::any_of(cameras, [](const auto& camera) {
                return renders_through_calibrated_lens(*camera);
            });
        }

        std::vector<std::array<float, 3>> deduplicated_camera_centers(
            const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras) {
            std::unordered_set<int> photographs;
            std::vector<std::array<float, 3>> centers;
            centers.reserve(cameras.size());
            for (const auto& camera : cameras) {
                if (!camera || !photographs.insert(camera->photograph_uid()).second)
                    continue;
                const auto center = camera->cam_position().cpu().to(lfs::core::DataType::Float32).contiguous();
                if (center.numel() != 3)
                    continue;
                const float* p = center.ptr<float>();
                if (std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]))
                    centers.push_back({p[0], p[1], p[2]});
            }
            return centers;
        }

        lfs::core::Tensor point_cloud_sh0(const lfs::core::PointCloud& cloud) {
            if (!cloud.means.is_valid() || !cloud.colors.is_valid() || cloud.means.ndim() != 2 ||
                cloud.means.shape()[1] != 3 || cloud.colors.shape() != cloud.means.shape() ||
                (cloud.colors.dtype() != lfs::core::DataType::UInt8 &&
                 cloud.colors.dtype() != lfs::core::DataType::Float32)) {
                return {};
            }
            lfs::core::Tensor colors;
            if (cloud.colors.dtype() == lfs::core::DataType::UInt8) {
                colors = cloud.colors.to(lfs::core::Device::GPU).to(lfs::core::DataType::Float32);
                colors.div_(255.0f);
            } else {
                colors = cloud.colors.to(lfs::core::Device::GPU);
            }
            constexpr float kShC0 = 0.28209479177387814f;
            const size_t n = static_cast<size_t>(cloud.means.shape()[0]);
            if (n > static_cast<size_t>(std::numeric_limits<int>::max()))
                return {};
            const int row_count = static_cast<int>(n);
            return colors.sub(0.5f).div(kShC0).reshape({row_count, 1, 3}).contiguous();
        }

        SourceMaskPolicy sky_source_masks(const lfs::core::param::OptimizationParameters& opt) {
            return {.ignored_below = ignored_below(opt.mask_mode, opt.mask_threshold),
                    .invert = training_inverts_masks(opt.mask_mode, opt.invert_masks),
                    .use_alpha = opt.use_alpha_as_mask};
        }

        // The whole reconstruction, never the max_cap seed sample the model starts from, so a fresh start and a
        // resume build the skysphere's SfM support from the same landmarks.
        std::shared_ptr<lfs::core::PointCloud> sfm_support_cloud(const lfs::core::Scene* scene,
                                                                 const lfs::core::param::TrainingParameters& params) {
            if (auto cloud = scene ? scene->getInitialPointCloud() : nullptr; cloud && cloud->means.is_valid())
                return cloud;
            auto loaded = loadInitialPointCloud(params, scene ? scene->getTrainingDataOrigin() : glm::vec3(0.0f));
            return loaded && *loaded && (*loaded)->means.is_valid() ? *loaded : nullptr;
        }

        // Prunes the support with the reconstruction's own seeds, independent of the model, as every start does.
        void set_sfm_support_from_cloud(BackgroundSH& sky, const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
                                        const lfs::core::PointCloud& cloud, const size_t refinement_horizon,
                                        const bool reject_seeds, const float capture_radius) {
            const auto means = cloud.means.to(lfs::core::Device::GPU).to(lfs::core::DataType::Float32);
            sky.set_sfm_support(cameras, means, refinement_horizon);
            if (!sky.has_sfm_support() || !reject_seeds)
                return;
            const auto sh0 = point_cloud_sh0(cloud);
            if (!sh0.is_valid() && sky.has_sky_prior())
                LOG_WARN("Original SfM colors unavailable; skipping sky seed rejection of the support");
            const auto rejected =
                sky.reject_sfm_seeds(cameras, means, sh0, deduplicated_camera_centers(cameras), capture_radius);
            LOG_INFO("SfM parallax support rejected {} isolated and {} sky landmarks", rejected.unresolved, rejected.sky);
        }

        float sky_reseed_min_distance(const bool use_lidar_priors, const float capture_radius) {
            return use_lidar_priors
                       ? std::max(18.0f, 1.2f * capture_radius)
                       : std::max(30.0f, 4.0f * capture_radius);
        }

        // Sealed pixels show a synthetic black/white background wherever the render is not yet solid.
        // Only rays that saturate the seal may train the appearance parameters; the splats keep the full gradient.
        gpu_ops::AppearanceGate seal_appearance_gate(const lfs::core::Tensor& seal,
                                                     const lfs::core::Tensor& alpha,
                                                     const int full_width, const int full_height,
                                                     const int tile_x, const int tile_y,
                                                     const int tile_width, const int tile_height) {
            const bool tile_inside =
                full_width > 0 && full_height > 0 && tile_x >= 0 && tile_y >= 0 && tile_width > 0 && tile_height > 0 &&
                static_cast<int64_t>(tile_x) + static_cast<int64_t>(tile_width) <= static_cast<int64_t>(full_width) &&
                static_cast<int64_t>(tile_y) + static_cast<int64_t>(tile_height) <= static_cast<int64_t>(full_height);
            const size_t full_pixels = static_cast<size_t>(full_width) * static_cast<size_t>(full_height);
            const size_t tile_pixels = static_cast<size_t>(tile_width) * static_cast<size_t>(tile_height);
            if (!tile_inside || !seal.is_valid() || seal.device() != lfs::core::Device::GPU ||
                seal.dtype() != lfs::core::DataType::UInt8 || !seal.is_contiguous() || seal.numel() != full_pixels ||
                !alpha.is_valid() || alpha.device() != lfs::core::Device::GPU ||
                alpha.dtype() != lfs::core::DataType::Float32 || !alpha.is_contiguous() ||
                alpha.numel() != tile_pixels)
                return {};
            return {.seal = seal,
                    .alpha = alpha,
                    .full_width = full_width,
                    .full_height = full_height,
                    .tile_x_offset = tile_x,
                    .tile_y_offset = tile_y};
        }

        void set_pool_training_budget(const bool active) {
            if (const auto set_budget = training_op_extensions(core::default_gpu_backend()).set_pool_training_budget)
                set_budget(active);
        }

        lfs::core::param::TrainingParameters with_colors_only(lfs::core::param::TrainingParameters params) {
            if (params.optimization.colors_only)
                params.optimization.freeze_all_but_colors();
            return params;
        }

        // The split is drawn over every photo before this, so the day keeps the full run's held-out photos.
        void keep_capture_day(std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
                              const std::unordered_map<int, lfs::core::PhotoExif>& exif,
                              const std::chrono::local_days day) {
            const size_t photos = cameras.size();
            std::erase_if(cameras, [&](const auto& camera) {
                const auto found = exif.find(camera->photograph_uid());
                return found == exif.end() || capture_day(found->second) != day;
            });
            LOG_INFO("{} of the {} photos were taken on {}, {} of them held out", cameras.size(), photos,
                     format_capture_day(day), std::ranges::count_if(cameras, [](const auto& camera) {
                         return camera->split() == lfs::core::CameraSplit::Eval;
                     }));
        }
    } // namespace

    void Trainer::adoptRestoredScene(lfs::core::Scene& scene) {
        assert(scene_ && (!strategy_ || scene.getTrainingModel() == &strategy_->get_model()));
        scene_->setLiveModelMutex(nullptr);
        scene_ = &scene;
        scene_->setLiveModelMutex(&render_mutex_);
        if (!staged_initialization_)
            return;
        staged_initialization_ = false;
        activateInitializationGlobals();
        configureTrainingImageCache();
    }

    void Trainer::activateInitializationGlobals() {
        set_pool_training_budget(true);
        owns_training_pool_budget_ = true;
        PerfBenchCollector::configure(params_.optimization.perf_bench,
                                      params_.optimization.perf_bench_warmup);
        PerfBenchCollector::instance().set_timing_queue(*training_queue_);
    }

    void Trainer::configureTrainingImageCache() {
        auto& cache_loader = lfs::io::CacheLoader::getInstance(
            params_.dataset.loading_params.use_cpu_memory);
        cache_loader.update_cache_params(
            params_.dataset.loading_params.use_cpu_memory,
            train_dataset_size_,
            params_.dataset.loading_params.min_cpu_free_GB,
            params_.dataset.loading_params.min_cpu_free_memory_ratio,
            params_.dataset.loading_params.print_cache_status,
            params_.dataset.loading_params.print_status_freq_num);
    }

    void Trainer::releaseInitializationGlobals() {
        if (owns_training_pool_budget_) {
            set_pool_training_budget(false);
            owns_training_pool_budget_ = false;
        }
    }

    void Trainer::publishInitialTrainingState(const bool reporting_best_effort) {
        if (evaluator_->is_enabled()) {
            try {
                evaluator_->write_training_config(params_);
            } catch (const std::exception& e) {
                if (!reporting_best_effort)
                    throw;
                LOG_WARN("Checkpoint restored, but writing its training config failed: {}", e.what());
            }
            std::string unreachable;
            for (const size_t step : lfs::training::unreachable_eval_steps(
                     params_.optimization.eval_steps, static_cast<size_t>(get_total_iterations())))
                unreachable += (unreachable.empty() ? "" : ", ") + lfs::core::format_count(step);
            if (!unreachable.empty()) {
                LOG_WARN("Evaluation steps beyond the last iteration {} never run: {}",
                         lfs::core::format_count(get_total_iterations()), unreachable);
            }
        }

        // Expose initial snapshot for Python control (iteration 0)
        {
            lfs::training::HookContext ctx{
                .iteration = current_iteration_.load(),
                .loss = current_loss_.load(),
                .num_gaussians = strategy_ ? reported_gaussian_count(strategy_->get_model()) : 0,
                .is_refining = strategy_ ? strategy_->is_refining(current_iteration_.load()) : false,
                .trainer = this};
            lfs::training::CommandCenter::instance().set_phase(lfs::training::TrainingPhase::SafeControl);
            lfs::training::CommandCenter::instance().update_snapshot(
                ctx, get_total_iterations(), is_paused_.load(), is_running_.load(), stop_requested_.load(),
                lfs::training::TrainingPhase::SafeControl);
        }
    }

    std::expected<void, std::string> Trainer::initialize(
        const lfs::core::param::TrainingParameters& params,
        std::vector<std::shared_ptr<core::Camera>> capture_cameras,
        std::optional<TemporalInitialization> temporal,
        const bool defer_initial_publication) {
        staged_initialization_ = defer_initial_publication;
        if (temporal && !params.temporal_training)
            return std::unexpected("Temporal initialization requires temporal training mode");
        if (const auto validation_error = params.validate(); !validation_error.empty()) {
            return std::unexpected("Invalid training parameters: " + validation_error);
        }
        if (const auto unavailable = unavailable_training_reason(
                params, lfs::core::default_gpu_backend(), training_loader_dependencies(params))) {
            return std::unexpected(*unavailable);
        }
        if (params.optimization.bg_mode == lfs::core::param::BackgroundMode::Image) {
            if (params.optimization.bg_image_path.empty()) {
                return std::unexpected(
                    "Image background mode requires a background image path");
            }
            std::error_code ec;
            if (!lfs::core::native_fs::is_regular_file(
                    params.optimization.bg_image_path, ec)) {
                return std::unexpected(std::format(
                    "Image background file does not exist or is not a regular file: '{}'",
                    lfs::core::path_to_utf8(
                        params.optimization.bg_image_path)));
            }
        }

        // Thread-safe initialization using mutex
        std::lock_guard<std::mutex> lock(init_mutex_);
        last_elongation_clamp_.reset();

        // Check again after acquiring lock (double-checked locking pattern)
        if (initialized_.load()) {
            LOG_INFO("Re-initializing trainer with new parameters");
            // Clean up existing state for re-initialization
            cleanup();
        }

        LOG_INFO("Initializing trainer with {} iterations", params.optimization.iterations);

        try {
            params_ = with_colors_only(params);
            params_.optimization.bg_modulation =
                (params_.optimization.bg_mode == lfs::core::param::BackgroundMode::Modulation);
            if (params_.optimization.colors_only)
                LOG_INFO("Colors only: geometry stays as loaded; the appearance model warms up for {} steps and fits its grid from step {}",
                         params_.optimization.ppisp_warmup_steps, params_.optimization.exposure_correction_grid_start_iter);
            depth_anchor_seed_.reset();
            bind_training_ops();

            // A staged startup trainer does not yet own process-wide training state.
            if (!defer_initial_publication)
                activateInitializationGlobals();

            if (params_.optimization.enable_sparsity) {
                const size_t stop_refine_limit = static_cast<size_t>(std::max(0, get_regular_iterations()));
                if (params_.optimization.stop_refine > stop_refine_limit) {
                    LOG_WARN("Sparsity: clamping stop_refine from {} to {} to freeze topology before pruning",
                             params_.optimization.stop_refine, stop_refine_limit);
                    params_.optimization.stop_refine = stop_refine_limit;
                    params_.optimization.start_refine =
                        std::min(params_.optimization.start_refine, stop_refine_limit);
                }
            }

            // Create DatasetConfig for lfs::training::CameraDataset
            lfs::training::DatasetConfig dataset_config;
            dataset_config.resize_factor = params.dataset.resize_factor;
            dataset_config.max_width = params.dataset.max_width;
            dataset_config.test_every = params.dataset.test_every;
            dataset_config.sharpen = params.dataset.loading_params.sharpen;
            try {
                dataset_config.input_lut = lfs::io::video::loadInputLut(params.dataset.loading_params.input_lut);
            } catch (const std::exception& e) {
                return std::unexpected(std::format("Cannot use the input LUT: {}", e.what()));
            }

            // Get enabled cameras with images from the scene
            std::vector<std::shared_ptr<lfs::core::Camera>> source_cameras;
            std::vector<std::shared_ptr<lfs::core::Camera>> train_cameras;
            std::vector<std::shared_ptr<lfs::core::Camera>> val_cameras;
            if (scene_) {
                // Standalone checkpoint loading has already populated the scene from its dataset.
                const bool use_scene_cameras = capture_cameras.empty() &&
                                               (!params.temporal_training || params.resume_checkpoint.has_value());
                source_cameras = use_scene_cameras ? scene_->getActiveCameras() : std::move(capture_cameras);
                if (source_cameras.empty()) {
                    return std::unexpected("Scene has no active cameras enabled for training");
                }
                std::erase_if(source_cameras, [](const auto& camera) {
                    return !camera || !camera->has_image();
                });
                if (source_cameras.empty()) {
                    return std::unexpected(
                        "Scene has no cameras with image files available for training");
                }
                trains_camera_raw_ = std::ranges::any_of(source_cameras, [](const auto& camera) {
                    return lfs::core::is_camera_raw_file(camera->image_path());
                });
                if (trains_camera_raw_ && !params_.dataset.loading_params.use_16bit_color) {
                    LOG_INFO("Camera RAW images found: training with 16-bit color");
                    params_.dataset.loading_params.use_16bit_color = true;
                }

                const bool hold_out = params.optimization.holds_out_eval_images();
                const bool keep_project_split = params.resume_project && hold_out &&
                                                std::ranges::any_of(scene_->getAllCameras(), [](const auto& camera) {
                                                    return camera->split() == lfs::core::CameraSplit::Eval;
                                                });
                if (params.overrides.has_dataset_key("test_every") ||
                    (!keep_project_split &&
                     (params.overrides.has_optimization_key("enable_eval") ||
                      params.overrides.has_optimization_key("eval_all")))) {
                    if (params.resume_project)
                        LOG_INFO("Updating project camera split from explicit evaluation options");
                    std::sort(
                        source_cameras.begin(), source_cameras.end(),
                        [&](const auto& lhs, const auto& rhs) {
                            if (hold_out && !params.resume_checkpoint && lhs->image_name() != rhs->image_name())
                                return lhs->image_name() < rhs->image_name();
                            return lhs->uid() < rhs->uid();
                        });
                    assignEvaluationSplit(params, source_cameras);
                }

                if (params.optimization.enable_eval && params.optimization.eval_all) {
                    for (const auto& camera : source_cameras)
                        camera->set_split(lfs::core::CameraSplit::Train);
                }

                photograph_exif_.clear();
                const auto exif_start = std::chrono::steady_clock::now();
                auto exif = read_photograph_exif(source_cameras, params.dataset.data_path);
                for (size_t i = 0; i < source_cameras.size(); ++i)
                    photograph_exif_.emplace(source_cameras[i]->photograph_uid(), std::move(exif[i]));
                LOG_DEBUG("Read the EXIF of {} photographs in {:.1f} ms", photograph_exif_.size(),
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - exif_start).count());

                if (const auto day = params.dataset.capture_day) {
                    const size_t photos = source_cameras.size();
                    keep_capture_day(source_cameras, photograph_exif_, *day);
                    if (source_cameras.empty())
                        return std::unexpected(std::format("None of the {} photos was taken on {} (EXIF capture time)",
                                                           photos, format_capture_day(*day)));
                }

                train_frame_scale_ = camera_derived_frame_scale(source_cameras);
                legacy_view_uids_.clear();
                if (params.optimization.undistort) {
                    auto expanded = expand_camera_views(*scene_, source_cameras, &legacy_view_uids_);
                    if (!expanded)
                        return std::unexpected(std::string(expanded.error().user_message()));
                }

                // Put cameras into a canonical name-based order before dataset
                // creation so a given dataloader seed visits matching cameras
                // in the exact same order across runs and across frames.
                sort_cameras_for_deterministic_sampling(source_cameras);

                if (params.optimization.holds_out_eval_images()) {
                    for (const auto& camera : source_cameras) {
                        switch (camera->split()) {
                        case lfs::core::CameraSplit::Train:
                            train_cameras.push_back(camera);
                            break;
                        case lfs::core::CameraSplit::Eval:
                            val_cameras.push_back(camera);
                            break;
                        default:
                            assert(false && "Camera split must be Train or Eval");
                            break;
                        }
                    }
                    assert(train_cameras.size() + val_cameras.size() == source_cameras.size());
                }
            } else {
                return std::unexpected("No camera source available");
            }

            if (auto result = initialize_camera_loss_heatmap(source_cameras); !result) {
                return std::unexpected(result.error());
            }

            // Handle dataset split based on evaluation flag
            if (params.optimization.enable_eval && params.optimization.eval_all) {
                train_dataset_ = std::make_shared<CameraDataset>(
                    source_cameras, dataset_config, CameraDataset::Split::ALL);
                val_dataset_ = std::make_shared<CameraDataset>(
                    source_cameras, dataset_config, CameraDataset::Split::ALL);
                LOG_INFO("Training on all {} images and evaluating on them", train_dataset_->size());
            } else if (params.optimization.enable_eval) {
                train_dataset_ = std::make_shared<CameraDataset>(
                    train_cameras, dataset_config, CameraDataset::Split::ALL);
                val_dataset_ = std::make_shared<CameraDataset>(
                    val_cameras, dataset_config, CameraDataset::Split::ALL);
                if (train_dataset_->size() == 0) {
                    return std::unexpected("Evaluation split leaves no training images. Increase Test Every or disable evaluation.");
                }
                if (val_dataset_->size() == 0) {
                    return std::unexpected("Evaluation is enabled but the validation split is empty. Decrease Test Every or disable evaluation.");
                }
            } else {
                // Use all images for training
                train_dataset_ = std::make_shared<CameraDataset>(
                    source_cameras, dataset_config, CameraDataset::Split::ALL);
                val_dataset_ = nullptr;

                LOG_INFO("Using all {} images for training (no evaluation)",
                         train_dataset_->size());
            }

            train_dataset_size_ = train_dataset_->size();
            updateGTLoadConfigSnapshot();
            parent_charts_.clear();
            parent_mask_area_cache_.clear();
            // Match the former face-local TV coefficient, independent of
            // sparse UIDs or the number of allocated parent grid slots.
            grid_tv_samples_ = source_cameras.size();
            std::unordered_set<int> parents;
            for (const auto& view : source_cameras)
                if (view->is_undistort_prepared() && is_view(view->undistort_params()))
                    parents.insert(view->photograph_uid());
            grid_tv_samples_ += parents.size();
            // Without LensOps every face trains as a photograph of its own.
            const auto* const lens_ops = training_op_extensions(core::default_gpu_backend()).lens;
            for (const auto& view : train_dataset_->get_cameras()) {
                if (!lens_ops || !view->is_undistort_prepared() || !is_view(view->undistort_params()))
                    continue;
                auto& group = parent_charts_[view->photograph_uid()];
                const auto& p = view->undistort_params();
                group.lenses.push_back(core::prepare_undistort_params(p, p.src_width, p.src_height,
                                                                      params.dataset.resize_factor, params.dataset.max_width));
                group.views.push_back(view->uid());
                group.cameras.push_back(view.get());
            }
            // Equal calibrations can have distinct photograph IDs. Key by
            // actual projection fields, excluding padding and pose.
            std::map<std::vector<float>, std::pair<int, float>> areas;
            for (auto& [uid, group] : parent_charts_) {
                std::vector<float> key;
                for (const auto& p : group.lenses) {
                    key.insert(key.end(), {p.src_fx, p.src_fy, p.src_cx, p.src_cy, p.dst_fx, p.dst_fy, p.dst_cx, p.dst_cy,
                                           float(p.src_width), float(p.src_height), float(p.dst_width), float(p.dst_height), float(p.model_type), float(p.num_distortion)});
                    key.insert(key.end(), std::begin(p.distortion), std::end(p.distortion));
                    key.insert(key.end(), std::begin(p.view_rotation), std::end(p.view_rotation));
                }
                auto [it, first] = areas.try_emplace(std::move(key), static_cast<int>(areas.size()), 0.f);
                if (first)
                    it->second.second = lens_ops->faces_area(group.lenses);
                group.lens_group_id = it->second.first;
                group.domain_area = it->second.second;
            }

            // If using Scene mode and no strategy yet, create one
            if (scene_ && !strategy_) {
                auto* model = scene_->getTrainingModel();
                if (!model) {
                    return std::unexpected("Scene has no training model set");
                }
                if (model->playback_timeline)
                    return std::unexpected("A splat with a clip schedule cannot be used as a training model");

                auto result = StrategyFactory::instance().create(params.optimization.strategy, *model);
                if (!result) {
                    return std::unexpected(result.error());
                }
                strategy_ = std::move(*result);
                LOG_DEBUG("Created {} strategy from Scene model", params.optimization.strategy);
            }

            auto& splat = strategy_->get_model();
            if (splat.playback_timeline)
                return std::unexpected("A splat with a clip schedule cannot be used as a training model");

            // Frozen rows share one learning-rate scale, and the noise must not move.
            if (params.freeze_lr_scale != 0.0f && noise_infill_rows(splat) > 0)
                return std::unexpected("--noise-infill-mesh needs --freeze-lr-scale 0");

            const int max_cap = with_noise_outside_cap(params.optimization, &splat).max_cap;
            if (max_cap > 0 && max_cap < splat.size()) {
                LOG_WARN("Max cap ({}) is less than initial splat count ({}), randomly selecting {} splats",
                         max_cap, splat.size(), max_cap);
                lfs::core::random_choose(splat, max_cap);
                syncTrainingSceneTopology(scene_, splat);
            }

            // Re-initialize strategy with new parameters
            splat.set_antialiased(params_.optimization.mip_filter);
            strategy_->set_training_dataset(train_dataset_);
            strategy_->initialize(get_runtime_optimization_params());
            strategy_->get_optimizer().phase_memory = {};
            apply_frozen_ranges_to_optimizer(
                splat,
                strategy_->get_optimizer(),
                params_.freeze_lr_scale);
            noise_infill_row_count_.store(noise_infill_rows(splat), std::memory_order_relaxed);
            {
                std::unique_lock<std::shared_mutex> render_lock(render_mutex_);
                if (auto result = ensureModelTensorAllocatorStorage(splat, "strategy initialization"); !result) {
                    return std::unexpected(result.error());
                }
            }
            LOG_DEBUG("Strategy initialized");

            // Initialize bilateral grid if enabled
            calibration_correction_.reset();
            if (params_.optimization.calibration_correction) {
                if (auto result = initialize_calibration_correction(); !result)
                    return std::unexpected(std::string(result.error().user_message()));
            }
            skybox_.reset();
            clear_skybox_snapshot();
            if (auto result = initialize_bilateral_grid(); !result) {
                return std::unexpected(result.error());
            }

            // Initialize PPISP if enabled
            if (auto result = initialize_ppisp(); !result) {
                return std::unexpected(result.error());
            }

            // Initialize PPISP controller if enabled
            if (auto result = initialize_ppisp_controller(); !result) {
                return std::unexpected(result.error());
            }

            // Validate masks if mask mode is enabled
            if (auto result = validate_masks(); !result) {
                return std::unexpected(result.error());
            }

            // Apply undistortion to camera intrinsics (params already precomputed at load time)
            if (params.optimization.undistort) {
                int prepared = 0;
                for (auto& cam : train_dataset_->get_cameras()) {
                    if (cam && cam->has_distortion()) {
                        cam->prepare_undistortion();
                        ++prepared;
                    }
                }
                if (val_dataset_) {
                    for (auto& cam : val_dataset_->get_cameras()) {
                        if (cam && cam->has_distortion()) {
                            cam->prepare_undistortion();
                        }
                    }
                }
                if (prepared > 0) {
                    LOG_INFO("Prepared undistortion for {} cameras", prepared);
                    configure_ppisp_vignetting();
                }
            }

            compute_sky_capture_volume();
            skybox_disable_nullspace_reg_ = false;
            lidar_enclosed_random_bg_.store(false, std::memory_order_release);
            lidar_scene_enclosed_ = false;
            cached_lidar_up_axis_.reset();
            solid_bg_hole_sealing_enabled_.store(false, std::memory_order_release);
            skybox_notice_.store(SkyboxNotice::None, std::memory_order_release);
            if (params_.optimization.bg_mode != lfs::core::param::BackgroundMode::Skysphere) {
                skybox_state_.store(SkyboxState::Off, std::memory_order_release);
            } else {
                auto& sky = ensure_skybox();
                if (!params_.resume_checkpoint.has_value() && !params_.resume_project.has_value() && train_dataset_) {
                    const auto summary = sky.fit_parallax_prior(
                        train_dataset_->get_cameras(),
                        /*retain_mv_thumbs=*/!params_.optimization.use_lidar_priors,
                        sky_source_masks(params_.optimization));
                    const bool sky_masks = any_skybox_segment_masks();
                    bool switched_from_closed = false;
                    if (sky.is_closed_black() && !sky_masks) {
                        // Skysphere was explicitly selected: never lock to dead black.
                        // Initialize neutral learnable SH and disable sky_nullspace_reg so FG is never eroded.
                        sky.initialize_neutral_learnable();
                        switched_from_closed = true;
                        skybox_disable_nullspace_reg_ = true;
                        skybox_notice_.store(SkyboxNotice::WeakDetectionNeutral, std::memory_order_release);
                        LOG_WARN("Weak sky signal detected; keeping skysphere active with neutral initialization and foreground protection");
                    } else {
                        skybox_disable_nullspace_reg_ = summary.narrow_sky;
                    }
                    if (!sky.is_closed_black()) {
                        if (eligible_for_sfm_support()) {
                            auto& model = strategy_->get_model();
                            const auto& cameras = train_dataset_->get_cameras();
                            const size_t refinement_horizon = static_cast<size_t>(
                                std::max(0, std::min<int>(static_cast<int>(params_.optimization.iterations),
                                                          static_cast<int>(params_.optimization.stop_refine))));
                            // Never the model's seeds: a resume cannot recover them, only the reconstruction.
                            if (const auto cloud = sfm_support_cloud(scene_, params_))
                                set_sfm_support_from_cloud(sky, cameras, *cloud, refinement_horizon,
                                                           eligible_for_sfm_seed_rejection(), sky_capture_radius_);
                            else
                                LOG_WARN("Original SfM support unavailable, keeping the directional prior");
                            if (eligible_for_sfm_seed_rejection()) {
                                const auto rejected = sky.reject_sfm_seeds(
                                    cameras, model.means(), model.sh0(), deduplicated_camera_centers(cameras),
                                    sky_capture_radius_, &model.opacity_raw(), /*prune_support=*/false);
                                LOG_INFO("SfM parallax support rejected {} isolated seeds", rejected.unresolved);
                                LOG_INFO("Sky init filter suppressed {} / {} far sky-triangulated COLMAP points",
                                         rejected.sky, model.size());
                            }
                            if (sky.has_sfm_support()) {
                                skybox_disable_nullspace_reg_ = true;
                                if (switched_from_closed)
                                    sky.build_multiview_thumbs(cameras, sky_source_masks(params_.optimization));
                            }
                        }
                        const bool use_prior_gate = !sky.has_sfm_support() &&
                                                    !params_.optimization.use_lidar_priors && sky.has_sky_prior();
                        sky.enable_residual_map(use_prior_gate, /*width=*/1024, sky.has_sfm_support() ? 512 : 256,
                                                /*warmup_start_step=*/400, /*warmup_ramp_steps=*/600);
                        if (!sky.has_sfm_support()) {
                            sky.clear_multiview_thumbs();
                        }
                    }
                }
                if (strategy_) {
                    const float min_blob_sky_dist = sky_reseed_min_distance(
                        params_.optimization.use_lidar_priors, sky_capture_radius_);
                    strategy_->set_blob_seed_reject_filter(
                        [this, min_blob_sky_dist](const float pos[3], const float rgb[3]) {
                            return skybox_ && !skybox_->is_closed_black() &&
                                   skybox_->is_sky_prior_point(pos, rgb, sky_capture_center_,
                                                               min_blob_sky_dist,
                                                               /*require_prior_agreement=*/true);
                        });
                }
                skybox_state_.store(SkyboxState::Active, std::memory_order_release);
                publish_skybox_snapshot();
            }

            pose_refinement_.reset();
            held_out_pose_groups_.clear();
            if (params.optimization.pose_opt) {
                const auto scene_cameras = scene_->getAllCameras();
                auto train = core::group_camera_views(train_dataset_->get_cameras(), scene_cameras);
                if (!train)
                    return std::unexpected(std::string(train.error().user_message()));
                if (val_dataset_ && !params.optimization.eval_all) {
                    auto held_out = core::group_camera_views(val_dataset_->get_cameras(), scene_cameras);
                    if (!held_out)
                        return std::unexpected(std::string(held_out.error().user_message()));
                    held_out_pose_groups_ = std::move(*held_out);
                }
                const bool couple_rigs = params.optimization.use_lidar_priors || has_native_lens(train_dataset_->get_cameras());
                auto refinement = CameraPoseRefinement::create(std::move(*train),
                                                               static_cast<int>(params.optimization.iterations),
                                                               couple_rigs);
                if (!refinement)
                    return std::unexpected(std::string(refinement.error().user_message()));
                pose_refinement_ = std::move(refinement).value();
            }

            // Initialize background color tensor from params
            {
                const auto& bg_color = params.optimization.bg_color;
                background_ = lfs::core::Tensor::empty({3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
                auto* bg_ptr = background_.ptr<float>();
                bg_ptr[0] = bg_color[0];
                bg_ptr[1] = bg_color[1];
                bg_ptr[2] = bg_color[2];
                background_ = background_.to(lfs::core::Device::GPU);
            }

            if (!defer_initial_publication)
                configureTrainingImageCache();

            const auto load_background_image = [defer_initial_publication](const auto& path, const lfs::io::LoadParams& load_params) {
                return defer_initial_publication
                           ? lfs::io::load_rgb_image_cpu_decoded(path, load_params)
                           : lfs::io::CacheLoader::getInstance().load_cached_image(path, load_params);
            };

            // Load background image if specified
            if (params_.optimization.bg_mode == lfs::core::param::BackgroundMode::Image &&
                !params_.optimization.bg_image_path.empty()) {
                try {
                    lfs::io::LoadParams load_params{
                        .resize_factor = 1,
                        .max_width = 0};
                    bg_image_base_ = load_background_image(params_.optimization.bg_image_path, load_params);
                    if (bg_image_base_.device() != lfs::core::Device::GPU) {
                        bg_image_base_ = bg_image_base_.to(lfs::core::Device::GPU);
                    }
                    if (bg_image_base_.shape()[0] != 3) {
                        return std::unexpected(std::format(
                            "Image background must have 3 RGB channels (got {})",
                            bg_image_base_.shape()[0]));
                    } else {
                        LOG_INFO("Background image: {} [{}x{}]",
                                 lfs::core::path_to_utf8(params_.optimization.bg_image_path),
                                 bg_image_base_.shape()[2], bg_image_base_.shape()[1]);
                    }
                } catch (const std::exception& e) {
                    return std::unexpected(std::format(
                        "Failed to load image background '{}': {}",
                        lfs::core::path_to_utf8(
                            params_.optimization.bg_image_path),
                        e.what()));
                }
            }

            // Create progress bar based on headless flag
            if (params.optimization.headless) {
                progress_ = std::make_unique<TrainingProgress>(
                    get_total_iterations(),
                    /*update_frequency=*/100);
                LOG_DEBUG("Progress bar initialized for {} total iterations", get_total_iterations());
            }

            // Initialize the evaluator - it handles all metrics internally
            if (params_.optimization.eval_green_infill && !lfs::core::param::eval_green_infill_mesh(params_.optimization))
                return std::unexpected(std::string(lfs::core::param::kEvalGreenInfillNeedsMesh));
            evaluator_ = std::make_unique<lfs::training::MetricsEvaluator>(params_, defer_initial_publication);
            if (training_ops_ != nullptr) {
                evaluator_->set_photometric(training_ops_->photometric);
            }
            if (lpips_weights_preparer_)
                evaluator_->set_lpips_weights_preparer(lpips_weights_preparer_);
            const glm::vec3 origin = scene_ ? scene_->getTrainingDataOrigin() : glm::vec3{0.0f};
            evaluator_->set_training_origin({origin.x, origin.y, origin.z});
            if (!params_.optimization.eval_mask.empty()) {
                auto installed = evaluator_->install_eval_mask_source({origin.x, origin.y, origin.z});
                if (!installed)
                    return std::unexpected(std::string(installed.error().user_message()));
                if (!*installed) {
                    if (const auto splat = lfs::core::param::parse_eval_mask_points(params_.optimization.eval_mask)) {
                        auto cloud = scene_ ? scene_->getInitialPointCloud() : nullptr;
                        if (!cloud || !cloud->means.is_valid() || cloud->means.numel() == 0) {
                            auto reloaded = lfs::training::loadInitialPointCloud(params_, origin);
                            if (!reloaded)
                                return std::unexpected(std::format("Evaluation mask 'points' needs the points training "
                                                                   "started from: {}",
                                                                   reloaded.error().user_message()));
                            cloud = std::move(*reloaded);
                        }
                        evaluator_->set_eval_points(lfs::training::EvaluationPoints{
                            .means = cloud->means.to(lfs::core::Device::GPU).to(lfs::core::DataType::Float32).contiguous(),
                            .radius = (*splat)[0],
                            .close = (*splat)[1]});
                        LOG_INFO("Evaluation mask: {} initial points, radius {} px, closed by {} px",
                                 cloud->means.shape()[0], (*splat)[0], (*splat)[1]);
                    } else if (lfs::core::param::is_eval_mask_cropbox(params_.optimization.eval_mask)) {
                        const auto cropbox = scene_ ? lfs::training::resolve_training_cropbox_geom(*scene_) : std::nullopt;
                        // A crop polygon trains as the ROI, but the evaluation mask stays box-only.
                        if (!cropbox || cropbox->is_polygon())
                            return std::unexpected("Evaluation mask 'cropbox' needs an enabled crop box on the training model");
                        evaluator_->set_eval_mesh(lfs::training::make_evaluation_box(
                            lfs::training::training_cropbox_model_corners(*cropbox), cropbox->inverse));
                        LOG_INFO("Evaluation mask: crop box{}", cropbox->inverse ? " (inverted)" : "");
                    } else {
                        LOG_INFO("Evaluation mask: {}", params_.optimization.eval_mask);
                    }
                }
            }
            reset_evaluation_appearance();
            // Held-out views are scored with the sky the run learned behind them.
            evaluator_->set_background_image([this](const lfs::core::Camera& reference,
                                                    const lfs::core::Camera& render_camera) -> lfs::core::Tensor {
                const auto& opt = params_.optimization;
                if (!skybox_active() || !skybox_)
                    return {};
                // A reference composited over the solid background is scored against that background.
                if (opt.mask_mode == lfs::core::param::MaskMode::None && opt.use_alpha_as_mask && reference.has_alpha())
                    return {};
                // A closed-scene black lock renders exact [0, 0, 0] everywhere; avoid allocating a full-res
                // sky buffer when the solid fallback background is already black.
                if (skybox_->is_closed_black() &&
                    opt.bg_color[0] == 0.0f && opt.bg_color[1] == 0.0f && opt.bg_color[2] == 0.0f) {
                    eval_skybox_bg_buffer_ = {};
                    return {};
                }
                skybox_->render(render_camera, eval_skybox_bg_buffer_);
                return eval_skybox_bg_buffer_;
            });
            LOG_DEBUG("Metrics evaluator initialized");

            // Resume from checkpoint if provided
            if (params_.resume_checkpoint.has_value()) {
                auto resume_result = load_checkpoint(*params_.resume_checkpoint);
                if (!resume_result) {
                    return std::unexpected(std::format("Failed to resume from checkpoint: {}", resume_result.error()));
                }
                LOG_INFO("Resumed training from checkpoint at iteration {}", *resume_result);

                // Reload bg_image if checkpoint restored different settings
                if (params_.optimization.bg_mode == lfs::core::param::BackgroundMode::Image &&
                    !bg_image_base_.is_valid()) {
                    if (params_.optimization.bg_image_path.empty()) {
                        return std::unexpected(
                            "Image background mode restored from checkpoint without a path");
                    }
                    std::error_code bg_path_error;
                    if (!lfs::core::native_fs::is_regular_file(
                            params_.optimization.bg_image_path,
                            bg_path_error)) {
                        return std::unexpected(std::format(
                            "Checkpoint image background file does not exist or is not a regular file: '{}'",
                            lfs::core::path_to_utf8(
                                params_.optimization.bg_image_path)));
                    }
                    try {
                        lfs::io::LoadParams load_params{.resize_factor = 1, .max_width = 0};
                        bg_image_base_ = load_background_image(params_.optimization.bg_image_path, load_params);
                        if (bg_image_base_.device() != lfs::core::Device::GPU) {
                            bg_image_base_ = bg_image_base_.to(lfs::core::Device::GPU);
                        }
                        if (bg_image_base_.shape()[0] != 3) {
                            return std::unexpected(std::format(
                                "Checkpoint image background must have 3 RGB channels (got {})",
                                bg_image_base_.shape()[0]));
                        } else {
                            LOG_INFO("Background image from checkpoint: {} [{}x{}]",
                                     lfs::core::path_to_utf8(params_.optimization.bg_image_path),
                                     bg_image_base_.shape()[2], bg_image_base_.shape()[1]);
                        }
                    } catch (const std::exception& e) {
                        return std::unexpected(std::format(
                            "Failed to load checkpoint image background '{}': {}",
                            lfs::core::path_to_utf8(
                                params_.optimization.bg_image_path),
                            e.what()));
                    }
                }
            }

            // Print configuration
            LOG_INFO("Strategy: {}", params.optimization.strategy);
            if (params.optimization.mask_mode != lfs::core::param::MaskMode::None) {
                static constexpr const char* MASK_MODE_NAMES[] = {"none", "segment", "ignore", "segment_and_ignore", "alpha_consistent"};
                LOG_INFO("Mask mode: {}", MASK_MODE_NAMES[static_cast<int>(params.optimization.mask_mode)]);
            }
            if (current_iteration_ > 0) {
                LOG_INFO("Starting from iteration: {}", current_iteration_.load());
            }
            if (!defer_initial_publication)
                publishInitialTrainingState();

            // Execute configured Python scripts to register iteration callbacks
            if (!python_scripts_.empty()) {
                auto py_result = lfs::python::run_scripts(python_scripts_);
                if (!py_result) {
                    return std::unexpected(std::format("Failed to run Python scripts: {}",
                                                       lfs::format_for_developer(py_result.error())));
                }
            }

            if (auto snapshot_service =
                    initialize_project_snapshot_service();
                !snapshot_service) {
                return std::unexpected(
                    std::format(
                        "Failed to initialize .licht snapshot service: {}",
                        lfs::format_for_developer(
                            snapshot_service.error())));
            }

            if (!params_.save_project_at_iteration.empty() && !saves_standalone_projects()) {
                auto chapters =
                    reserve_project_snapshot_chapters();
                if (!chapters) {
                    return std::unexpected(
                        std::format(
                            "Failed to stage .licht CPU chapters: {}",
                            lfs::format_for_developer(
                                chapters.error())));
                }
                prestaged_project_chapters_ =
                    std::move(*chapters);
                prestaged_project_request_id_ = 0;
                LOG_INFO(
                    "Reserved .licht snapshot UUID before optimizer start; "
                    "CPU chapters remain deferred to the safe point");
            }

            if (temporal) {
                std::unique_lock model_lock(render_mutex_);
                if (auto status = initialize_temporal_state(std::move(*temporal)); !status) {
                    initialized_ = false;
                    strategy_.reset();
                    model_lock.unlock();
                    cleanup();
                    return std::unexpected(lfs::format_for_developer(status.error()));
                }
            }
            initialized_ = true;

            return {};
        } catch (const std::exception& e) {
            if (temporal) {
                {
                    std::unique_lock model_lock(render_mutex_);
                    initialized_ = false;
                    strategy_.reset();
                }
                cleanup();
            }
            return std::unexpected(std::format("Failed to initialize trainer: {}", e.what()));
        }
    }

    lfs::Status Trainer::initialize_temporal_state(TemporalInitialization input) {
        const auto invalid = [](std::string message) {
            return lfs::Status::failure(lfs::make_error({
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Training,
                .user_message = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        };
        auto* temporal = dynamic_cast<ITemporalTrainingStrategy*>(strategy_.get());
        if (!temporal || temporal->temporal_motion())
            return invalid("Temporal training requires a new trainer with a temporal-capable strategy");
        if (auto error = params_.validate_temporal_options(); !error.empty())
            return invalid(std::move(error));
        if (ppisp_controller_pool_)
            return invalid("Temporal training requires evaluation, sparsity, PPISP controller and timelapse to be disabled");
        if (input.motion.empty() || input.motion.size() != strategy_->get_model().size())
            return invalid("Temporal training requires one motion row per initial Gaussian");
        if (std::ranges::any_of(input.motion, [](const auto& row) { return row.axial_quartic; }))
            return invalid("Temporal training does not support axial quartic motion");
        auto range = compute_temporal_range();
        if (!range)
            return lfs::Status::failure(std::move(range.error()));
        temporal->initialize_temporal_motion(input.motion);
        temporal_range_ = *range;
        strategy_->get_model().temporal_time_range = temporal_range_;
        return {};
    }

    lfs::Result<core::TemporalSplatTimeRange> Trainer::compute_temporal_range() const {
        core::TemporalSplatTimeRange range{std::numeric_limits<double>::infinity(), 0.0};
        if (train_dataset_) {
            for (size_t i = 0; i < train_dataset_->size(); ++i) {
                const auto* camera = train_dataset_->get_camera(i);
                const auto seconds = core::temporalObservationTime(camera);
                if (!seconds)
                    return seconds.error();
                range.first_seconds = std::min(range.first_seconds, *seconds);
                range.last_seconds = std::max(range.last_seconds, *seconds);
            }
        }
        if (!range.valid())
            return lfs::make_error({.code = lfs::ErrorCode::InvalidArgument,
                                    .domain = lfs::ErrorDomain::Training,
                                    .user_message = "Temporal training requires at least two observation times",
                                    .detection = LFS_SOURCE_SITE_CURRENT()});
        return range;
    }

    Trainer::~Trainer() {
        shutdown();
        // The step measurement must not outlive the training that made it.
        if (!staged_initialization_)
            lfs::core::set_measured_frame_headroom_bytes(0);
        releaseInitializationGlobals();
    }

    void Trainer::restore_camera_poses_before_reset() {
        if (pose_refinement_) {
            std::unique_lock lock(render_mutex_);
            pose_refinement_->restore();
        }
    }

    void Trainer::prewarm_image_decoders() {
        // Only GPU decoding has decoders to warm; other backends decode on the CPU.
        if (image_decoder_warmup_.valid() || !scene_ ||
            !lfs::io::PipelinedImageLoader::decodes_on_gpu(core::default_gpu_backend()))
            return;
        const auto cameras = scene_->getActiveCameras();
        const bool uses_sidecars =
            params_.optimization.use_depth_loss ||
            params_.optimization.use_normal_loss ||
            params_.optimization.mask_mode != lfs::core::param::MaskMode::None ||
            (params_.optimization.use_alpha_as_mask && scene_->imagesHaveAlpha());
        if (non_jpeg_ratio(cameras) > NON_JPEG_THRESHOLD ||
            !dataset_wants_gpu_jpeg_decode(
                cameras,
                params_.dataset.loading_params.use_16bit_color,
                uses_sidecars,
                params_.optimization.undistort,
                params_.dataset.loading_params.sharpen.enabled() || !params_.dataset.loading_params.input_lut.empty()))
            return;
        image_decoder_warmup_ = std::async(std::launch::async, [] {
            return std::make_unique<lfs::io::ImageDecoderWarmup>(JPEG_HOT_DECODER_POOL_SIZE);
        });
    }

    std::shared_ptr<lfs::io::PipelinedImageLoader> Trainer::getActiveImageLoader() const {
        std::lock_guard<std::mutex> lock(active_image_loader_mutex_);
        return active_image_loader_;
    }

    std::function<void(std::uint64_t)> Trainer::release_image_cache_for_snapshot() const {
        return [loader = getActiveImageLoader()](const std::uint64_t bytes) {
            if (loader)
                loader->release_host_cache(static_cast<size_t>(bytes));
#ifdef __GLIBC__
            // Image buffers freed by eviction, or by the loader a finished run already destroyed,
            // stay in the allocator's arenas until trimmed.
            malloc_trim(0);
#endif
        };
    }

    Trainer::GTLoadConfigSnapshot Trainer::getGTLoadConfigSnapshot() const {
        std::lock_guard<std::mutex> lock(gt_load_config_mutex_);
        return gt_load_config_snapshot_;
    }

    std::shared_ptr<Trainer::CameraLossHeatmapState> Trainer::getCameraLossHeatmap() const {
        std::lock_guard<std::mutex> lock(camera_loss_heatmap_mutex_);
        return camera_loss_heatmap_;
    }

    void Trainer::setCameraLossHeatmap(std::shared_ptr<CameraLossHeatmapState> heatmap) {
        std::lock_guard<std::mutex> lock(camera_loss_heatmap_mutex_);
        camera_loss_heatmap_ = std::move(heatmap);
    }

    std::expected<void, std::string> Trainer::ensureModelTensorAllocatorStorage(
        lfs::core::SplatData& model,
        const std::string_view reason) {
        if (!splat_tensor_allocator_) {
            return {};
        }

        if (auto result = lfs::training::migrateTrainingModelToAllocator(
                params_, model, splat_tensor_allocator_);
            !result) {
            return std::unexpected(std::format(
                "Failed to keep training model in Vulkan-external storage after {}: {}",
                reason,
                result.error()));
        }
        return {};
    }

    std::expected<Trainer::CameraMetricsSnapshot, std::string> Trainer::computeCameraMetrics(
        lfs::core::Camera& camera,
        const bool include_ssim,
        CameraMetricsAppearanceConfig appearance) {
        if (!initialized_.load() || !strategy_) {
            return std::unexpected("trainer is not initialized");
        }
        const lfs::core::TensorWorkQueue::Scope metrics_scope(*metrics_queue_);
        auto params = getParams();
        const auto gt_config = getGTLoadConfigSnapshot();
        params.dataset.resize_factor = gt_config.resize_factor;
        params.dataset.max_width = gt_config.max_width;
        const auto& opt_params = params.optimization;

        std::vector<CameraMetricsInputCacheEntry::MaskFileStamp> current_mask_stamps;
        {
            const auto active_mask_paths =
                camera.has_in_memory_mask() ? camera.extra_mask_paths() : camera.all_mask_paths();
            current_mask_stamps.reserve(active_mask_paths.size());
            for (const auto& mp : active_mask_paths) {
                CameraMetricsInputCacheEntry::MaskFileStamp stamp{};
                std::error_code ec;
                if (!mp.empty() && lfs::core::native_fs::is_regular_file(mp, ec) && !ec) {
                    stamp.exists = true;
                    ec.clear();
                    const auto sz = lfs::core::native_fs::file_size(mp, ec);
                    if (!ec)
                        stamp.size = sz;
                    ec.clear();
                    const auto mtime = lfs::core::native_fs::last_write_time(mp, ec);
                    if (!ec)
                        stamp.mtime_ticks = static_cast<std::int64_t>(mtime.time_since_epoch().count());
                }
                current_mask_stamps.push_back(stamp);
            }
        }

        const auto cache_matches = [&camera, &gt_config, &opt_params, &current_mask_stamps](
                                       const CameraMetricsInputCacheEntry& entry) {
            return entry.camera_uid == camera.uid() &&
                   entry.image_path == camera.image_path() &&
                   entry.mask_path == camera.mask_path() &&
                   entry.extra_mask_paths == camera.extra_mask_paths() &&
                   entry.mask_file_stamps == current_mask_stamps &&
                   entry.mask_revision == camera.mask_revision() &&
                   entry.gt_config.resize_factor == gt_config.resize_factor &&
                   entry.gt_config.max_width == gt_config.max_width &&
                   entry.gt_config.undistort == gt_config.undistort &&
                   entry.gt_config.input_lut == gt_config.input_lut &&
                   entry.mask_mode == static_cast<int>(opt_params.mask_mode) &&
                   entry.use_alpha_as_mask == opt_params.use_alpha_as_mask &&
                   entry.invert_masks == opt_params.invert_masks &&
                   entry.mask_threshold == opt_params.mask_threshold &&
                   entry.undistort_prepared == camera.is_undistort_prepared() &&
                   entry.eval_space == static_cast<int>(opt_params.eval_space) &&
                   entry.eval_bit_depth == static_cast<int>(opt_params.eval_bit_depth) &&
                   entry.bg_color == opt_params.bg_color &&
                   entry.inputs.gt_image.is_valid();
        };

        EvaluationViewInputs cached_inputs;
        {
            std::lock_guard lock(camera_metrics_input_cache_mutex_);
            const auto entry = std::find_if(
                camera_metrics_input_cache_.begin(),
                camera_metrics_input_cache_.end(),
                cache_matches);
            if (entry != camera_metrics_input_cache_.end()) {
                entry->last_used = ++camera_metrics_input_cache_clock_;
                cached_inputs = entry->inputs;
            }
        }

        lfs::core::TensorExecutionTarget reader_queue = *metrics_queue_;

        const auto image_loader = getActiveImageLoader();
        auto prepared = prepare_evaluation_view(
            camera, params,
            [&](lfs::core::Camera& render_camera, const float dilation_scale)
                -> lfs::Result<EvaluationRenderResult> {
                const std::shared_lock lock(render_mutex_);
                // Exclude the non-refining optimizer writes for the metric read window
                // so the live model cannot be mutated mid-render.
                const std::shared_lock model_read_lock(model_access_mutex_);
                const ops::ScopedArenaTimeout arena_timeout(training_session_ops(), 100);
                try {
                    beginModelRead(reader_queue);
                } catch (const std::exception& e) {
                    // LFS-CENSUS-OK(empty-catch): converted into a typed evaluation error
                    return evaluation_error(std::format("metric read window unavailable: {}", e.what()),
                                            LFS_SOURCE_SITE_CURRENT());
                }

                RenderOutput output;
                lfs::core::Tensor raw_image;
                try {
                    auto& model = strategy_->get_model();
                    auto& background = background_;
                    lfs::core::Tensor metric_bg_image;
                    if (skybox_active() && skybox_ &&
                        !(opt_params.mask_mode == lfs::core::param::MaskMode::None &&
                          opt_params.use_alpha_as_mask && camera.has_alpha())) {
                        skybox_->render(render_camera, metric_bg_image);
                    }
                    if (params.optimization.raster_backend() == lfs::core::param::RasterBackendId::ThreeDGUT) {
                        if (training_ops_ == nullptr || training_ops_->gsplat == nullptr) {
                            throw std::runtime_error(*unavailable_training_family(
                                lfs::core::default_gpu_backend(), Family::Gsplat));
                        }
                        if (!metrics_gsplat_saved_.backend) {
                            metrics_gsplat_saved_.backend = training_ops_->gsplat->create();
                        }
                        output = gsplat_infer(*training_ops_->gsplat, metrics_gsplat_saved_,
                                              render_camera, model, background, 1.0f, params.optimization.mip_filter,
                                              lfs::core::param::is_eval_mask_depth(params.optimization.eval_mask) ? GsplatRenderMode::RGB_D : GsplatRenderMode::RGB,
                                              metric_bg_image,
                                              {.surface_depth = params.optimization.surface_consistent_depth});
                    } else {
                        if (training_ops_ == nullptr || training_ops_->fast == nullptr) {
                            throw std::runtime_error(*unavailable_training_family(
                                lfs::core::default_gpu_backend(), Family::Fast));
                        }
                        if (!metrics_fast_saved_.backend) {
                            metrics_fast_saved_.backend = training_ops_->fast->create();
                        }
                        output = fast_infer(
                            *training_ops_->fast, metrics_fast_saved_,
                            render_camera, model, background,
                            params.optimization.mip_filter, metric_bg_image, false, dilation_scale,
                            {.surface_depth = params.optimization.surface_consistent_depth});
                    }

                    raw_image = output.image;
                    if (appearance.enabled) {
                        output.image = applyPPISPForViewport(
                            output.image, render_camera.uid(), appearance.overrides,
                            appearance.use_controller);
                    }
                } catch (const std::exception& e) {
                    try {
                        endModelRead(reader_queue);
                    } catch (const std::exception& end_error) {
                        LOG_ERROR(
                            "computeCameraMetrics: reader-done record failed during degradation: {}",
                            end_error.what());
                    }
                    return evaluation_error(std::format("metric render unavailable: {}", e.what()),
                                            LFS_SOURCE_SITE_CURRENT());
                }
                try {
                    endModelRead(reader_queue);
                } catch (const std::exception& e) {
                    // LFS-CENSUS-OK(empty-catch): converted into a typed evaluation error
                    return evaluation_error(std::format("metric read-window close failed: {}", e.what()),
                                            LFS_SOURCE_SITE_CURRENT());
                }
                return EvaluationRenderResult{
                    .output = std::move(output),
                    .raw_image = std::move(raw_image)};
            },
            cached_inputs.gt_image.is_valid() ? &cached_inputs : nullptr,
            image_loader.get(),
            evaluator_ ? evaluator_->mask_sources() : lfs::training::EvaluationMaskSources{},
            {}, lfs::training::kEvaluationWarpSupersample, gt_config.input_lut);
        if (!prepared)
            return std::unexpected(std::string(prepared.error().detail()));

        if (!cached_inputs.gt_image.is_valid()) {
            std::lock_guard lock(camera_metrics_input_cache_mutex_);
            camera_metrics_input_cache_.push_back(CameraMetricsInputCacheEntry{
                .camera_uid = camera.uid(),
                .image_path = camera.image_path(),
                .mask_path = camera.mask_path(),
                .extra_mask_paths = camera.extra_mask_paths(),
                .mask_file_stamps = std::move(current_mask_stamps),
                .mask_revision = camera.mask_revision(),
                .gt_config = gt_config,
                .mask_mode = static_cast<int>(opt_params.mask_mode),
                .use_alpha_as_mask = opt_params.use_alpha_as_mask,
                .invert_masks = opt_params.invert_masks,
                .mask_threshold = opt_params.mask_threshold,
                .undistort_prepared = camera.is_undistort_prepared(),
                .eval_space = static_cast<int>(opt_params.eval_space),
                .eval_bit_depth = static_cast<int>(opt_params.eval_bit_depth),
                .bg_color = opt_params.bg_color,
                .inputs = prepared->inputs,
                .last_used = ++camera_metrics_input_cache_clock_});
            while (camera_metrics_input_cache_.size() > 4) {
                const auto lru = std::min_element(
                    camera_metrics_input_cache_.begin(),
                    camera_metrics_input_cache_.end(),
                    [](const auto& lhs, const auto& rhs) {
                        return lhs.last_used < rhs.last_used;
                    });
                camera_metrics_input_cache_.erase(lru);
            }
        }

        auto gt_image = prepared->inputs.gt_image;
        auto mask = prepared->metric_mask;
        auto rendered = prepared->output.image;

        CameraMetricsSnapshot snapshot;
        snapshot.used_mask = mask.is_valid();

        try {
            const PSNR psnr_metric(1.0f);
            snapshot.psnr = psnr_metric.compute(rendered, gt_image, mask);

            if (include_ssim) {
                SSIM ssim_metric(true);
                snapshot.ssim = ssim_metric.compute_evaluation(
                    rendered, gt_image, mask, prepared->erode_ssim_mask, camera.image_name());
            }
        } catch (const std::exception& e) {
            return std::unexpected(e.what());
        }

        if (!std::isfinite(snapshot.psnr) ||
            (snapshot.ssim.has_value() && !std::isfinite(*snapshot.ssim))) {
            return std::unexpected("metric computation produced non-finite values");
        }

        return snapshot;
    }

    void Trainer::updateGTLoadConfigSnapshot() {
        GTLoadConfigSnapshot snapshot;
        if (train_dataset_) {
            snapshot.resize_factor = std::max(1, train_dataset_->get_resize_factor());
            snapshot.max_width = train_dataset_->get_max_width();
            snapshot.dataset_loaded = true;
            snapshot.input_lut = train_dataset_->get_input_lut();

            for (const auto& cam : train_dataset_->get_cameras()) {
                if (cam && cam->is_undistort_prepared()) {
                    snapshot.undistort = true;
                    break;
                }
            }
        }

        std::lock_guard<std::mutex> lock(gt_load_config_mutex_);
        gt_load_config_snapshot_ = snapshot;
    }

    void Trainer::setActiveImageLoader(std::shared_ptr<lfs::io::PipelinedImageLoader> loader) {
        std::lock_guard<std::mutex> lock(active_image_loader_mutex_);
        active_image_loader_ = std::move(loader);
    }

    void Trainer::clearActiveImageLoader() {
        if (strategy_) {
            strategy_->set_image_loader(nullptr);
        }
        setActiveImageLoader(nullptr);
    }

    void Trainer::shutdown() {
        if (shutdown_complete_.exchange(true)) {
            return;
        }

        LOG_DEBUG("Trainer shutdown");
        if (scene_ && scene_->liveModelMutex() == &render_mutex_) {
            scene_->setLiveModelMutex(nullptr);
        }
        stop_requested_ = true;

        if (!staged_initialization_)
            lfs::core::image_io::wait_for_pending_saves();

        if (callback_queue_) {
            try {
                callback_queue_->wait();
            } catch (const std::exception& e) { LOG_WARN("callback queue drain failed: {}", e.what()); }
        }

        if (training_queue_) {
            try {
                training_queue_->wait();
            } catch (const std::exception& e) { LOG_WARN("training queue drain failed: {}", e.what()); }
        }

        if (metrics_queue_) {
            try {
                metrics_queue_->wait();
            } catch (const std::exception& e) { LOG_WARN("metrics queue drain failed: {}", e.what()); }
        }

        try {
            lfs::core::TensorCompletion completion;
            completion.include(lfs::core::default_gpu_backend());
            completion.wait();
        } catch (const std::exception& e) {
            LOG_ERROR("Trainer::shutdown device barrier failed (continuing): {}", e.what());
        } catch (...) {
            LOG_ERROR("Trainer::shutdown device barrier failed (unknown; continuing)");
        }

        finish_project_writer();
        // Its hooks still queued, such as the end of the save just joined, would otherwise
        // run later with this trainer gone.
        ControlBoundary::instance().discard_callbacks(this);
        project_snapshot_service_.reset();

        const bool exiting_headless = params_.optimization.headless;

        if (strategy_) {
            strategy_->set_image_loader(nullptr);
        }
        background_ = {};
        bg_mix_buffer_ = {};
        bg_image_base_ = {};
        bg_image_cache_.clear();
        if (const auto* const lens = training_op_extensions(core::default_gpu_backend()).lens)
            lens->release_caches();
        random_bg_buffer_ = {};
        solid_penalty_grad_alpha_ = {};
        pipelined_mask_ = {};
        pipelined_depth_ = {};
        pipelined_normal_ = {};
        photo_saved_ = {};
        roi_report_photo_ = {};
        gsplat_saved_ = {};
        metrics_gsplat_saved_ = {};
        fast_saved_ = {};
        metrics_fast_saved_ = {};
        photo_loss_ = {};
        photo_grad_corrected_ = {};
        photo_grad_raw_ = {};
        training_ops_ = nullptr;
        pipelined_prior_target_width_ = 0;
        pipelined_prior_target_height_ = 0;
        pipelined_depth_own_size_ = false;
        pipelined_normal_own_size_ = false;
        pipelined_normal_failed_ = false;
        pipelined_prior_step_hint_.reset();
        loss_accumulator_ = {};
        depth_loss_scalar_ = {};
        depth_loss_grad_ = {};
        depth_loss_grad_alpha_ = {};
        depth_loss_partials_ = {};
        normal_loss_scalar_ = {};
        normal_loss_grad_ = {};
        normal_loss_partials_ = {};
        normal_consistency_scalar_ = {};
        normal_consistency_partials_ = {};
        normal_prior_depth_scalar_ = {};
        clear_lidar_buffers();
        lidar_priors_.reset();
        lidar_priors_active_ = false;
        densification_error_map_ = {};
        clearEdgeWeightCache();
        clear_thin_structure_cache();
        gradient_residual_workspace_ = {};
        strategy_.reset();
        bilateral_grid_.reset();
        ppisp_.reset();
        ppisp_controller_pool_.reset();
        pose_refinement_.reset();
        calibration_correction_.reset();
        skybox_.reset();
        skybox_state_.store(SkyboxState::Off, std::memory_order_release);
        skybox_notice_.store(SkyboxNotice::None, std::memory_order_release);
        lidar_enclosed_random_bg_.store(false, std::memory_order_release);
        lidar_scene_enclosed_ = false;
        cached_lidar_up_axis_.reset();
        solid_bg_hole_sealing_enabled_.store(false, std::memory_order_release);
        user_edited_bg_ = false;
        skybox_disable_nullspace_reg_ = false;
        sky_capture_center_ = {0.0f, 0.0f, 0.0f};
        sky_capture_radius_ = 0.0f;
        clear_skybox_snapshot();
        skybox_bg_buffer_ = {};
        eval_skybox_bg_buffer_ = {};
        skybox_black_bg_ = {};
        ppisp_exif_exposure_mean_.reset();
        eval_ppisp_applied_.store(0);
        eval_ppisp_exif_.store(0);
        eval_ppisp_nearest_.store(0);
        popspa_controller_.reset();
        popspa_optimizer_.reset();
        popspa_dataset_validated_ = false;
        popspa_completed_iteration_.store(-1);
        evaluator_.reset();
        progress_.reset();
        temporal_range_.reset();
        train_dataset_.reset();
        val_dataset_.reset();
        updateGTLoadConfigSnapshot();
        setCameraLossHeatmap(nullptr);
        setActiveImageLoader(nullptr);

        callback_queue_.reset();
        callback_busy_ = false;

        metrics_queue_.reset();

        destroySyncPrimitives();
        training_queue_.reset();

        if (!exiting_headless && !staged_initialization_ && !gpu_device_lost()) {
            // Never let a
            // poisoned device context turn arena full_reset into std::terminate.
            try {
                lfs::core::Tensor::trim_memory_pool();
            } catch (const std::exception& e) {
                LOG_ERROR("Trainer::shutdown trim_memory_pool failed (continuing): {}",
                          e.what());
            } catch (...) {
                LOG_ERROR("Trainer::shutdown trim_memory_pool failed (unknown; continuing)");
            }
            if (const auto reset_arena = training_session_ops().reset_arena) {
                try {
                    reset_arena();
                } catch (const std::exception& e) {
                    LOG_ERROR("Trainer::shutdown arena full_reset failed (continuing): {}",
                              e.what());
                } catch (...) {
                    LOG_ERROR("Trainer::shutdown arena full_reset failed (unknown; continuing)");
                }
            }
            try {
                lfs::core::TensorCompletion completion;
                completion.include(lfs::core::default_gpu_backend());
                completion.wait();
            } catch (const std::exception& e) {
                LOG_ERROR("Trainer::shutdown final device barrier failed (continuing): {}", e.what());
            } catch (...) {
                LOG_ERROR("Trainer::shutdown final device barrier failed (unknown; continuing)");
            }
        }
        LOG_DEBUG("GPU memory released");

        initialized_ = false;
        pause_requested_ = false;
        is_paused_ = false;
        {
            std::lock_guard<std::mutex> lock(params_mutex_);
            is_running_ = false;
        }
    }

    void Trainer::preserve_active_mask_preprocessing(
        lfs::core::param::TrainingParameters& update) const {
        if (!mask_preprocessing_active_)
            return;

        auto& opt = update.optimization;
        const auto& current = params_.optimization;
        const bool changed =
            opt.mask_mode != current.mask_mode ||
            opt.invert_masks != current.invert_masks ||
            opt.mask_threshold != current.mask_threshold ||
            opt.use_alpha_as_mask != current.use_alpha_as_mask;
        if (!changed)
            return;

        opt.mask_mode = current.mask_mode;
        opt.invert_masks = current.invert_masks;
        opt.mask_threshold = current.mask_threshold;
        opt.use_alpha_as_mask = current.use_alpha_as_mask;
        LOG_WARN("Mask settings are fixed while training runs; reset training to change them");
    }

    std::optional<lfs::core::param::TrainingParameters> Trainer::consume_pending_params_locked(
        bool& bg_image_path_changed,
        bool& bg_setting_changed,
        bool& mask_setting_changed,
        std::string& validation_error) {
        if (!pending_params_) {
            return std::nullopt;
        }
        auto update = std::move(pending_params_);
        pending_params_.reset();
        preserve_active_popspa_parameters(*update);
        preserve_active_mask_preprocessing(*update);
        validation_error = update->validate();
        if (!validation_error.empty()) {
            return std::nullopt;
        }
        bg_image_path_changed =
            update->optimization.bg_image_path != params_.optimization.bg_image_path;
        bg_setting_changed =
            update->optimization.bg_mode != params_.optimization.bg_mode ||
            update->optimization.bg_color != params_.optimization.bg_color;
        mask_setting_changed =
            update->optimization.mask_mode != params_.optimization.mask_mode ||
            update->optimization.invert_masks != params_.optimization.invert_masks ||
            update->optimization.mask_threshold != params_.optimization.mask_threshold ||
            update->optimization.use_alpha_as_mask != params_.optimization.use_alpha_as_mask;
        params_ = *update;
        return update;
    }

    lfs::Status Trainer::setParams(const lfs::core::param::TrainingParameters& params) {
        if (const auto validation_error = params.validate(); !validation_error.empty()) {
            LOG_ERROR("Rejected invalid training parameter update: {}", validation_error);
            return lfs::Status::failure(training_parameter_update_error(
                validation_error, LFS_SOURCE_SITE_CURRENT()));
        }

        auto accepted = with_colors_only(params);
        if (trains_camera_raw_)
            accepted.dataset.loading_params.use_16bit_color = true;
        accepted.optimization.bg_modulation =
            (accepted.optimization.bg_mode == lfs::core::param::BackgroundMode::Modulation);
        std::optional<lfs::core::param::TrainingParameters> update;
        bool bg_image_path_changed = false;
        bool bg_setting_changed = false;
        bool mask_setting_changed = false;
        std::string validation_error;
        {
            std::lock_guard<std::mutex> lock(params_mutex_);
            pending_params_ = std::move(accepted);
            // A running trainer installs the update at its next safe point.
            if (is_running_.load(std::memory_order_acquire))
                return {};
            // Stopped-state check and installation remain atomic under params_mutex_.
            update = consume_pending_params_locked(
                bg_image_path_changed, bg_setting_changed, mask_setting_changed, validation_error);
        }
        if (!validation_error.empty()) {
            LOG_ERROR("Rejected invalid training parameter update after preserving active settings: {}",
                      validation_error);
            return lfs::Status::failure(training_parameter_update_error(
                validation_error, LFS_SOURCE_SITE_CURRENT()));
        }
        if (update && !gpu_device_lost()) {
            apply_param_side_effects(*update, bg_image_path_changed, bg_setting_changed, mask_setting_changed);
        }
        return {};
    }

    void Trainer::set_lpips_weights_preparer(std::function<std::optional<core::nn::WeightFile>()> preparer) {
        lpips_weights_preparer_ = std::move(preparer);
        if (evaluator_)
            evaluator_->set_lpips_weights_preparer(lpips_weights_preparer_);
    }

    void Trainer::apply_pending_params_at_safe_point() {
        std::optional<lfs::core::param::TrainingParameters> update;
        bool bg_image_path_changed = false;
        bool bg_setting_changed = false;
        bool mask_setting_changed = false;
        std::string validation_error;
        {
            std::lock_guard<std::mutex> lock(params_mutex_);
            update = consume_pending_params_locked(
                bg_image_path_changed, bg_setting_changed, mask_setting_changed, validation_error);
        }
        if (!validation_error.empty()) {
            LOG_ERROR("Rejected invalid training parameter update after preserving active settings: {}",
                      validation_error);
            return;
        }
        if (update && !gpu_device_lost()) {
            apply_param_side_effects(*update, bg_image_path_changed, bg_setting_changed, mask_setting_changed);
        }
    }

    void Trainer::apply_param_side_effects(
        const lfs::core::param::TrainingParameters& params,
        const bool bg_image_path_changed,
        const bool bg_setting_changed,
        const bool mask_setting_changed) {
        {
            // Metrics render under render_mutex_ shared and read background_ directly.
            // Publish the parameter-dependent tensors as one exclusive update.
            const std::unique_lock<std::shared_mutex> render_lock(render_mutex_);
            if (skybox_) {
                const size_t refinement_horizon = static_cast<size_t>(
                    std::max(0, std::min<int>(static_cast<int>(params.optimization.iterations),
                                              static_cast<int>(params.optimization.stop_refine))));
                skybox_->update_sfm_refinement_horizon(refinement_horizon);
            }
            if (!params.optimization.calibration_correction)
                calibration_correction_.reset();
            else if (initialized_ && !calibration_correction_) {
                if (auto result = initialize_calibration_correction(); !result)
                    LOG_ERROR("{}", result.error().user_message());
            }
            // A skysphere learned earlier in the run is kept when the mode switches away and back.
            if (initialized_) {
                if (params.optimization.bg_mode != lfs::core::param::BackgroundMode::Skysphere) {
                    lidar_enclosed_random_bg_.store(false, std::memory_order_release);
                    skybox_state_.store(SkyboxState::Off, std::memory_order_release);
                    skybox_notice_.store(SkyboxNotice::None, std::memory_order_release);
                    skybox_bg_buffer_ = {};
                    eval_skybox_bg_buffer_ = {};
                    if (skybox_)
                        skybox_->sky_votes() = {};
                    clear_skybox_snapshot();
                } else if (lidar_scene_enclosed_ && !any_skybox_segment_masks()) {
                    lidar_enclosed_random_bg_.store(true, std::memory_order_release);
                    skybox_state_.store(SkyboxState::Off, std::memory_order_release);
                    skybox_notice_.store(SkyboxNotice::None, std::memory_order_release);
                    skybox_disable_nullspace_reg_ = false;
                    skybox_bg_buffer_ = {};
                    eval_skybox_bg_buffer_ = {};
                    clear_skybox_snapshot();
                    skybox_.reset();
                } else {
                    lidar_enclosed_random_bg_.store(false, std::memory_order_release);
                    const bool freshly_created = !skybox_;
                    auto& sky = ensure_skybox();
                    if (freshly_created && params.optimization.use_lidar_priors && train_dataset_) {
                        const auto summary = sky.fit_parallax_prior(
                            train_dataset_->get_cameras(), /*retain_mv_thumbs=*/false,
                            sky_source_masks(params.optimization));
                        skybox_disable_nullspace_reg_ = summary.narrow_sky;
                    }
                    if (sky.is_closed_black() && !any_skybox_segment_masks()) {
                        sky.initialize_neutral_learnable();
                        skybox_disable_nullspace_reg_ = true;
                        skybox_notice_.store(SkyboxNotice::WeakDetectionNeutral, std::memory_order_release);
                    } else if (freshly_created) {
                        skybox_notice_.store(SkyboxNotice::None, std::memory_order_release);
                    }
                    if (freshly_created && params.optimization.use_lidar_priors && !sky.is_closed_black()) {
                        sky.enable_residual_map(/*use_prior_gate=*/false, /*width=*/1024, /*height=*/256,
                                                /*warmup_start_step=*/400, /*warmup_ramp_steps=*/600);
                    }
                    skybox_state_.store(SkyboxState::Active, std::memory_order_release);
                    publish_skybox_snapshot();
                }
                configure_ppisp_vignetting(&params);
            }
            const bool bg_mode_is_image =
                params.optimization.bg_mode == lfs::core::param::BackgroundMode::Image;

            // Load/reload background image if needed
            if (bg_mode_is_image && bg_image_path_changed &&
                !params.optimization.bg_image_path.empty() &&
                lfs::core::native_fs::exists(params.optimization.bg_image_path)) {
                try {
                    auto& loader = lfs::io::CacheLoader::getInstance();
                    lfs::io::LoadParams load_params{
                        .resize_factor = 1,
                        .max_width = 0};
                    bg_image_base_ = loader.load_cached_image(params.optimization.bg_image_path, load_params);
                    if (bg_image_base_.device() != lfs::core::Device::GPU) {
                        bg_image_base_ = bg_image_base_.to(lfs::core::Device::GPU);
                    }
                    clearBackgroundImageCache();
                    if (bg_image_base_.shape()[0] != 3) {
                        LOG_WARN("Background image has {} channels, expected 3 (RGB)", bg_image_base_.shape()[0]);
                        bg_image_base_ = {};
                        std::lock_guard<std::mutex> lock(params_mutex_);
                        params_.optimization.bg_mode = lfs::core::param::BackgroundMode::SolidColor;
                    } else {
                        LOG_INFO("Background image: {} [{}x{}]",
                                 lfs::core::path_to_utf8(params.optimization.bg_image_path),
                                 bg_image_base_.shape()[2], bg_image_base_.shape()[1]);
                    }
                } catch (const std::exception& e) {
                    LOG_WARN("Failed to load background image: {}", e.what());
                    std::lock_guard<std::mutex> lock(params_mutex_);
                    params_.optimization.bg_mode = lfs::core::param::BackgroundMode::SolidColor;
                }
            }

            if (!bg_mode_is_image && (bg_image_base_.is_valid() || !bg_image_cache_.empty())) {
                clearBackgroundImageCache();
                bg_image_base_ = {};
            }

            // Update background color tensor if changed
            const auto& bg_color = params.optimization.bg_color;
            if (background_.is_valid()) {
                auto bg_cpu = lfs::core::Tensor::empty({3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
                auto* bg_ptr = bg_cpu.ptr<float>();
                bg_ptr[0] = bg_color[0];
                bg_ptr[1] = bg_color[1];
                bg_ptr[2] = bg_color[2];
                background_ = bg_cpu.to(lfs::core::Device::GPU);
            }
        }
        if (bg_setting_changed) {
            user_edited_bg_ = user_edited_bg_ || initialized_;
            solid_bg_hole_sealing_enabled_.store(false, std::memory_order_release);
        } else if (initialized_ && mask_setting_changed) {
            evaluate_solid_bg_hole_sealing();
        }
    }

    TrainingProgress::Phase Trainer::get_progress_phase(
        const int iter,
        const bool in_controller_phase) const {

        if (popspa_controller_.is_initialized() && iter >= get_regular_iterations()) {
            switch (popspa_controller_.phase()) {
            case POPSpaPhase::FirstScore:
            case POPSpaPhase::SecondScore: return TrainingProgress::Phase::Score;
            case POPSpaPhase::Recover:
            case POPSpaPhase::Complete: return TrainingProgress::Phase::Recover;
            default: return TrainingProgress::Phase::Sparse;
            }
        }
        if (in_controller_phase) {
            return TrainingProgress::Phase::Controller;
        }

        const bool in_sparsification = get_active_sparsify_steps() > 0 &&
                                       iter > get_sparsity_boundary_iteration();
        if (in_sparsification) {
            return TrainingProgress::Phase::Sparse;
        }

        if (strategy_ && strategy_->is_refining(iter)) {
            return TrainingProgress::Phase::Refine;
        }

        return TrainingProgress::Phase::Train;
    }

    std::uint64_t Trainer::request_project_save(
        std::filesystem::path path,
        std::vector<std::byte> preview_png,
        std::optional<ProjectSnapshotDocumentContext>
            document_context) {
        return enqueue_project_save(std::move(path), std::move(preview_png), std::move(document_context), std::nullopt);
    }

    std::uint64_t Trainer::enqueue_project_save(std::filesystem::path path, std::vector<std::byte> preview_png,
                                                std::optional<ProjectSnapshotDocumentContext> document_context, std::optional<int> scheduled_iteration) {
        if (path.empty()) {
            if (auto bound = bound_project_path()) {
                path = std::move(*bound);
            }
        }
        if (path.empty()) {
            std::lock_guard lock(project_snapshot_mutex_);
            const auto request_id =
                next_project_snapshot_request_id_++;
            if (scheduled_iteration)
                scheduled_save_ = ScheduledSave{request_id, *scheduled_iteration, path};
            fail_project_request_locked(request_id, "No project destination is bound for this trainer");
            LOG_ERROR("Cannot save project snapshot: {}", last_project_writer_error_);
            return request_id;
        }
        attach_live_document_context(document_context);
        auto chapters =
            reserve_project_snapshot_chapters();
        std::lock_guard lock(project_snapshot_mutex_);
        const auto request_id =
            next_project_snapshot_request_id_++;
        if (scheduled_iteration)
            scheduled_save_ = ScheduledSave{request_id, *scheduled_iteration, path};
        if (!chapters) {
            const auto message =
                lfs::format_for_developer(
                    chapters.error());
            fail_project_request_locked(request_id, message, chapters.error());
            LOG_ERROR("Cannot reserve .licht snapshot identity: {}", message);
            return request_id;
        }
        if (requested_project_request_id_) {
            supersede_project_request_locked(*requested_project_request_id_);
        }
        (*chapters)->document_context =
            std::move(document_context);
        if ((*chapters)->document_context &&
            pending_snapshot_finish_reason_ !=
                lfs::io::project::
                    TrainingFinishReason::None) {
            (*chapters)
                ->document_context->metrics
                .finish_reason =
                pending_snapshot_finish_reason_;
        }
        // Coalesce to the newest destination. The next post-step safe point
        // consumes this request.
        prestaged_project_chapters_ =
            std::move(*chapters);
        prestaged_project_request_id_ =
            request_id;
        requested_project_path_ = std::move(path);
        requested_project_preview_png_ =
            std::move(preview_png);
        requested_project_request_id_ =
            request_id;
        requested_project_write_kind_ =
            ProjectSnapshotWriteKind::
                Explicit;
        requested_project_base_commit_uuid_ =
            {};
        requested_project_autosave_sequence_ =
            0;
        return request_id;
    }

    std::uint64_t
    Trainer::request_project_autosave(
        std::filesystem::path master_path,
        const lfs::core::Uuid
            base_explicit_commit_uuid,
        const std::uint64_t
            autosave_sequence,
        std::optional<
            ProjectSnapshotDocumentContext>
            document_context) {
        auto chapters =
            reserve_project_snapshot_chapters();
        std::lock_guard lock(
            project_snapshot_mutex_);
        const auto request_id =
            next_project_snapshot_request_id_++;
        if (!chapters ||
            master_path.empty() ||
            base_explicit_commit_uuid.is_nil() ||
            autosave_sequence == 0) {
            if (!chapters)
                fail_project_request_locked(request_id, lfs::format_for_developer(chapters.error()), chapters.error());
            else
                fail_project_request_locked(request_id, "Autosave request has an invalid master binding");
            return request_id;
        }
        if (requested_project_request_id_) {
            supersede_project_request_locked(*requested_project_request_id_);
        }
        (*chapters)->document_context =
            std::move(document_context);
        prestaged_project_chapters_ =
            std::move(*chapters);
        prestaged_project_request_id_ =
            request_id;
        requested_project_path_ =
            std::move(master_path);
        requested_project_preview_png_.clear();
        requested_project_request_id_ =
            request_id;
        requested_project_write_kind_ =
            ProjectSnapshotWriteKind::
                Autosave;
        requested_project_base_commit_uuid_ =
            base_explicit_commit_uuid;
        requested_project_autosave_sequence_ =
            autosave_sequence;
        return request_id;
    }

    // Step-boundary saves and explicit requests consume the shared prestaged
    // slot, so the at-iteration hook reserves again when its chapters are gone.
    void Trainer::reserve_project_hook_chapters() {
        {
            std::lock_guard lock(project_snapshot_mutex_);
            if (prestaged_project_chapters_)
                return;
        }
        auto chapters = reserve_project_snapshot_chapters();
        std::lock_guard lock(project_snapshot_mutex_);
        if (prestaged_project_chapters_)
            return;
        if (!chapters) {
            LOG_ERROR("Cannot reserve .licht snapshot UUID for save-project-at-iter: {}",
                      lfs::format_for_developer(chapters.error()));
            return;
        }
        prestaged_project_chapters_ = std::move(*chapters);
        prestaged_project_request_id_ = 0;
    }

    void Trainer::cancel_project_snapshot_request(
        const std::uint64_t request_id,
        const lfs::Error& reason) {
        const auto message =
            lfs::format_for_developer(reason);
        std::lock_guard lock(
            project_snapshot_mutex_);
        fail_project_request_locked(
            request_id, message, reason);
        if (requested_project_request_id_ &&
            *requested_project_request_id_ ==
                request_id) {
            requested_project_path_.reset();
            requested_project_preview_png_.clear();
            requested_project_request_id_.reset();
            requested_project_write_kind_ =
                ProjectSnapshotWriteKind::Explicit;
            requested_project_base_commit_uuid_ = {};
            requested_project_autosave_sequence_ = 0;
        }
        if (prestaged_project_request_id_ ==
            request_id) {
            prestaged_project_chapters_.reset();
            prestaged_project_request_id_ = 0;
        }
        if (prepared_project_request_id_ ==
            request_id) {
            clear_prepared_project_request();
        }
    }

    lfs::Result<void>
    Trainer::initialize_project_snapshot_service() {
        if (!project_snapshot_service_ || !strategy_) {
            return lfs::Status::failure(
                project_snapshot_error(
                    lfs::ErrorCode::FailedPrecondition,
                    "Trainer has no snapshot service or strategy",
                    LFS_SOURCE_SITE_CURRENT()));
        }
        const auto checkpoint_params =
            params_for_project_snapshot();
        const std::array<lfs::core::TensorExecutionTarget, 3>
            mutating_queues{
                *training_queue_,
                *metrics_queue_,
                *callback_queue_,
            };
        const TrainingSnapshotCaptureRequest request{
            .iteration = project_snapshot_iteration(),
            .strategy = *strategy_,
            .params = checkpoint_params,
            .bilateral_grid = bilateral_grid_.get(),
            .ppisp = ppisp_.get(),
            .ppisp_controller_pool =
                controller_pool_for_save(
                    current_iteration_.load()),
            .popspa_controller = popspa_controller_.is_initialized() ? &popspa_controller_ : nullptr,
            .popspa_optimizer = popspa_controller_.is_initialized() ? popspa_optimizer_.get() : nullptr,
            .calibration_correction = calibration_correction_.get(),
            .skybox = skybox_.get(),
            .capture_range = temporal_range_,
            .mutating_queues = mutating_queues,
        };
        return project_snapshot_service_->initialize(
            request);
    }

    lfs::Result<
        std::shared_ptr<ProjectSnapshotChapters>>
    Trainer::reserve_project_snapshot_chapters() const {
        if (!scene_) {
            return project_snapshot_error(
                lfs::ErrorCode::FailedPrecondition,
                "Snapshot scene is unavailable",
                LFS_SOURCE_SITE_CURRENT());
        }
        const auto training_uuid =
            scene_->getTrainingModelNodeUuid();
        if (training_uuid.is_nil()) {
            return project_snapshot_error(
                lfs::ErrorCode::FailedPrecondition,
                "Snapshot scene has no training-model UUID",
                LFS_SOURCE_SITE_CURRENT());
        }

        auto chapters =
            std::make_shared<ProjectSnapshotChapters>();
        chapters->snapshot_uuid =
            lfs::core::generate_uuid_v4();
        return chapters;
    }

    Trainer::ProjectSnapshotRuntimeMetrics
    Trainer::get_project_snapshot_metrics() const {
        ProjectSnapshotRuntimeMetrics result;
        if (project_snapshot_service_) {
            result.capture =
                project_snapshot_service_->metrics();
        }
        std::lock_guard lock(project_snapshot_mutex_);
        result.last_path = last_project_snapshot_path_;
        result.writer_failed_before_publish = writer_failed_before_publish_;
        result.last_writer_error =
            last_project_writer_error_;
        result.last_writer_typed_error =
            last_project_writer_typed_error_;
        const auto step_metrics =
            project_step_regression_.metrics();
        result.pre_snapshot_step_mean_ms =
            step_metrics.pre_snapshot.mean_ms;
        result.pre_snapshot_step_first_iteration =
            step_metrics.pre_snapshot
                .first_iteration;
        result.pre_snapshot_step_last_iteration =
            step_metrics.pre_snapshot
                .last_iteration;
        result.pre_snapshot_step_samples =
            step_metrics.pre_snapshot
                .sample_count;
        result.post_resume_step_mean_ms =
            step_metrics.post_resume.mean_ms;
        result.post_resume_step_first_iteration =
            step_metrics.post_resume
                .first_iteration;
        result.post_resume_step_last_iteration =
            step_metrics.post_resume
                .last_iteration;
        result.post_resume_step_samples =
            step_metrics.post_resume
                .sample_count;
        result.post_resume_step_regression_percent =
            step_metrics.regression_percent;
        result.step_regression_gate_evaluated =
            step_metrics.gate_evaluated;
        result.step_regression_within_gate =
            step_metrics.within_gate;
        result.writer_in_flight =
            project_writer_in_flight_.load(
                std::memory_order_acquire);
        result.request_pending =
            requested_project_path_
                .has_value() ||
            result.writer_in_flight;
        result.last_completed_request_id =
            last_completed_project_request_id_;
        result.last_failed_request_id =
            last_failed_project_request_id_;
        result.last_autosave_sequence =
            last_completed_autosave_sequence_;
        result.last_completed_was_autosave =
            last_completed_was_autosave_;
        return result;
    }

    std::optional<std::uint64_t>
    Trainer::acknowledge_superseded_unpublished_writer_failure(
        const std::uint64_t adopted_snapshots) {
        std::lock_guard lock(project_snapshot_mutex_);
        if (is_running_.load(std::memory_order_acquire) ||
            project_writer_in_flight_.load(std::memory_order_acquire) ||
            requested_project_path_.has_value() ||
            prepared_project_snapshot_.has_value()) {
            return std::nullopt;
        }
        const std::uint64_t completed =
            project_snapshot_service_ ? project_snapshot_service_->metrics().completed_snapshots : 0;
        if (completed > adopted_snapshots && !writer_failed_before_publish_) {
            return std::nullopt;
        }
        if (!writer_failed_before_publish_ && last_project_writer_error_.empty()) {
            return std::nullopt;
        }
        writer_failed_before_publish_ = false;
        last_project_writer_error_.clear();
        last_project_writer_typed_error_.reset();
        return completed;
    }

    void Trainer::join_finished_project_writer() {
        if (project_writer_thread_.joinable() &&
            project_writer_done_.load(
                std::memory_order_acquire)) {
            project_writer_thread_.join();
        }
    }

    void Trainer::wait_for_project_writer() {
        if (project_writer_thread_.joinable()) {
            project_writer_thread_.join();
        }
    }

    void Trainer::finish_project_writer() {
        if (project_writer_thread_.joinable()) {
            project_writer_thread_.join();
        }
        project_writer_done_.store(
            true, std::memory_order_release);
        project_writer_in_flight_.store(
            false, std::memory_order_release);
        abandon_pending_project_requests(
            "The pending project snapshot was abandoned before capture");
    }

    std::optional<Trainer::ScheduledSaveFailure> Trainer::take_scheduled_save_failure() {
        std::lock_guard lock(project_snapshot_mutex_);
        return std::exchange(scheduled_save_failure_, std::nullopt);
    }

    void Trainer::supersede_project_request_locked(std::uint64_t request_id) {
        constexpr auto message = "A newer project snapshot request replaced the pending request";
        fail_project_request_locked(request_id, message, project_snapshot_error(lfs::ErrorCode::Cancelled, message, LFS_SOURCE_SITE_CURRENT()));
    }

    void Trainer::fail_project_request_locked(std::uint64_t request_id, std::string_view message, std::optional<lfs::Error> error) {
        if (request_id != 0) {
            if (last_completed_project_request_id_ >= request_id || last_failed_project_request_id_ >= request_id)
                return;
            last_failed_project_request_id_ = request_id;
        }
        if (!error) {
            error = project_snapshot_error(lfs::ErrorCode::Internal, std::string(message), LFS_SOURCE_SITE_CURRENT());
        }
        last_project_writer_error_ = message;
        last_project_writer_typed_error_ = error;
        if (scheduled_save_ && scheduled_save_->request_id == request_id) {
            if (error->code() != lfs::ErrorCode::Cancelled)
                scheduled_save_failure_ = ScheduledSaveFailure{request_id, scheduled_save_->iteration, std::move(scheduled_save_->destination), *error};
            scheduled_save_.reset();
        }
    }

    void Trainer::clear_prepared_project_request() {
        prepared_project_snapshot_.reset();
        prepared_project_path_.clear();
        prepared_project_preview_png_.clear();
        prepared_project_iteration_ = 0;
        prepared_project_request_id_ = 0;
        prepared_project_write_kind_ =
            ProjectSnapshotWriteKind::Explicit;
        prepared_project_base_commit_uuid_ = {};
        prepared_project_autosave_sequence_ = 0;
    }

    void Trainer::abandon_pending_project_requests(
        const std::string_view reason) {
        std::lock_guard lock(project_snapshot_mutex_);
        // Zero also denotes an unused slot; only terminalize tracked requests.
        if (requested_project_request_id_ && *requested_project_request_id_ != 0) {
            fail_project_request_locked(
                *requested_project_request_id_, reason);
        }
        if (prepared_project_request_id_ != 0) {
            fail_project_request_locked(
                prepared_project_request_id_, reason);
        }
        if (prestaged_project_request_id_ != 0) {
            fail_project_request_locked(
                prestaged_project_request_id_, reason);
        }
        requested_project_path_.reset();
        requested_project_preview_png_.clear();
        requested_project_request_id_.reset();
        requested_project_write_kind_ =
            ProjectSnapshotWriteKind::Explicit;
        requested_project_base_commit_uuid_ = {};
        requested_project_autosave_sequence_ = 0;
        prestaged_project_chapters_.reset();
        popspa_cli_project_chapters_.reset();
        prestaged_project_request_id_ = 0;
        clear_prepared_project_request();
    }

    namespace {
        // What the save hooks say of a failed save: why it failed. Most save errors share one
        // message meant for people, and only their detail says why.
        std::string save_error_text(const lfs::Error& error) {
            if (const auto detail = error.detail(); !detail.empty()) {
                return std::string(detail);
            }
            const auto message = error.user_message();
            return message.empty() ? lfs::format_for_developer(error) : std::string(message);
        }

        // Which kind of save the save hooks are told of. The last save is the one the
        // trainer writes as training ends; why training ended says which kind it is.
        SaveType save_type(const bool standalone, const Trainer::ProjectSnapshotWriteKind write_kind,
                           const bool last_save,
                           const lfs::io::project::TrainingFinishReason finish_reason) {
            if (standalone) {
                return SaveType::Standalone;
            }
            if (write_kind == Trainer::ProjectSnapshotWriteKind::Autosave) {
                return SaveType::Autosave;
            }
            if (!last_save) {
                return SaveType::Save;
            }
            switch (finish_reason) {
            case lfs::io::project::TrainingFinishReason::Error:
                return SaveType::Emergency;
            case lfs::io::project::TrainingFinishReason::UserStopped:
                return SaveType::Stopped;
            default:
                return SaveType::Final;
            }
        }

        // What on_save_end is told: the save as it started, and how its write ended.
        HookContext ended_save(HookContext ctx, const bool ok, std::string error,
                               const std::uint64_t generation,
                               const std::filesystem::path& path,
                               const std::chrono::steady_clock::time_point began) {
            auto end = std::make_shared<SaveRecord>(*ctx.save);
            end->ok = ok;
            end->error = std::move(error);
            end->generation = generation;
            end->seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - began)
                               .count();
            if (ok) {
                std::error_code ec;
                if (const auto size = lfs::core::native_fs::file_size(path, ec); !ec) {
                    end->bytes = size;
                }
            }
            ctx.save = std::move(end);
            return ctx;
        }
    } // namespace

    HookContext Trainer::save_hook_context(const int iteration, const lfs::core::Uuid& snapshot_uuid,
                                           const std::filesystem::path& path, const bool standalone,
                                           const ProjectSnapshotWriteKind write_kind) {
        return HookContext{
            .iteration = iteration,
            .loss = current_loss_.load(),
            .num_gaussians = strategy_ ? reported_gaussian_count(strategy_->get_model()) : 0,
            // A save outside training (Save As through a finished trainer) may hold
            // a strategy never initialized to train: it has no refine window.
            .is_refining = strategy_ && isInitialized() ? strategy_->is_refining(iteration) : false,
            .trainer = this,
            .save = std::make_shared<SaveRecord>(SaveRecord{
                .snapshot_id = snapshot_uuid.to_string(),
                .path = lfs::core::path_to_utf8(path),
                .type = save_type(standalone, write_kind,
                                  saving_model_.load(std::memory_order_acquire),
                                  pending_snapshot_finish_reason_)})};
    }

    void Trainer::run_save_hooks() {
        save_hooks_running_.fetch_add(1, std::memory_order_acq_rel);
        const auto running = makeScopeGuard([this] {
            save_hooks_running_.fetch_sub(1, std::memory_order_acq_rel);
        });
        // The other hooks stay queued for the drain at the end of their step.
        ControlBoundary::instance().drain_callbacks({ControlHook::SaveStart, ControlHook::SaveEnd});
    }

    void Trainer::queue_refused_save(const HookContext& ctx, std::string error) {
        auto& boundary = ControlBoundary::instance();
        boundary.notify(ControlHook::SaveStart, ctx);
        boundary.notify(ControlHook::SaveEnd, ended_save(ctx, false, std::move(error), 0, {},
                                                         std::chrono::steady_clock::now()));
    }

    void Trainer::prepare_project_snapshot_at_safe_point(
        const int capture_iteration,
        const std::filesystem::path& requested_path,
        std::vector<std::byte> preview_png,
        const std::uint64_t request_id,
        const ProjectSnapshotWriteKind write_kind,
        const lfs::core::Uuid
            base_explicit_commit_uuid,
        const std::uint64_t autosave_sequence,
        const bool retried_if_refused) {
        join_finished_project_writer();
        if (write_kind ==
            ProjectSnapshotWriteKind::Autosave) {
            std::lock_guard lock(
                project_snapshot_mutex_);
            fail_project_request_locked(
                request_id,
                "Training-time autosave is light-only and does not capture a checkpoint");
            if (prestaged_project_request_id_ ==
                request_id) {
                prestaged_project_chapters_.reset();
                prestaged_project_request_id_ = 0;
            }
            LOG_INFO(
                "Refusing training autosave checkpoint capture for request {}",
                request_id);
            return;
        }
        if (project_writer_in_flight_.load(
                std::memory_order_acquire)) {
            if (retried_if_refused)
                return;
            LOG_INFO(
                "Coalescing .licht snapshot request at iteration {} "
                "because the prior project writer is still active",
                capture_iteration);
            std::lock_guard lock(project_snapshot_mutex_);
            if (requested_project_request_id_ &&
                *requested_project_request_id_ !=
                    request_id) {
                supersede_project_request_locked(request_id);
                return;
            }
            requested_project_path_ = requested_path;
            requested_project_preview_png_ =
                std::move(preview_png);
            requested_project_request_id_ =
                request_id;
            requested_project_write_kind_ =
                write_kind;
            requested_project_base_commit_uuid_ =
                base_explicit_commit_uuid;
            requested_project_autosave_sequence_ =
                autosave_sequence;
            return;
        }

        auto path = requested_path;
        if (request_id == 0)
            reserve_project_hook_chapters();
        lfs::core::Uuid snapshot_uuid;
        bool standalone = false;
        {
            std::lock_guard lock(
                project_snapshot_mutex_);
            const bool cli_capture = request_id == 0 && popspa_cli_project_chapters_ &&
                                     std::ranges::contains(params_.save_project_at_iteration,
                                                           static_cast<size_t>(capture_iteration));
            const auto& reserved = cli_capture ? popspa_cli_project_chapters_ : prestaged_project_chapters_;
            if (!reserved || (!cli_capture && prestaged_project_request_id_ != request_id) ||
                reserved->snapshot_uuid.is_nil()) {
                if (request_id && requested_project_path_)
                    supersede_project_request_locked(request_id);
                else if (!retried_if_refused)
                    fail_project_request_locked(request_id, "Snapshot UUID was not reserved for this request");
                LOG_ERROR(
                    "Cannot prepare .licht snapshot: snapshot UUID "
                    "was not reserved before the optimizer safe point");
                return;
            }
            snapshot_uuid = reserved->snapshot_uuid;
            standalone = reserved->standalone;
        }

        const auto refuse = [&](const lfs::Error& error) {
            const auto message =
                lfs::format_for_developer(
                    error);
            LOG_ERROR(
                "Failed to prepare .licht training snapshot "
                "at iteration {}: {}",
                capture_iteration, message);
            if (retried_if_refused)
                return;
            queue_refused_save(
                save_hook_context(capture_iteration, snapshot_uuid, path, standalone, write_kind),
                save_error_text(error));
            std::lock_guard lock(project_snapshot_mutex_);
            if (requested_project_path_ && request_id)
                supersede_project_request_locked(request_id);
            else
                fail_project_request_locked(request_id, message, error);
            if (prestaged_project_request_id_ ==
                request_id) {
                prestaged_project_chapters_.reset();
                prestaged_project_request_id_ = 0;
            }
        };
        if (!project_snapshot_service_ || !strategy_ || !scene_)
            return refuse(project_snapshot_error(lfs::ErrorCode::FailedPrecondition,
                                                 "Trainer has no snapshot service, strategy, or scene", LFS_SOURCE_SITE_CURRENT()));
        if (path.empty() || path.extension() != ".licht")
            return refuse(project_snapshot_error(lfs::ErrorCode::InvalidArgument,
                                                 path.empty() ? "No project destination is bound for this trainer" : "Project snapshot destination must end in .licht",
                                                 LFS_SOURCE_SITE_CURRENT()));

        const auto checkpoint_params =
            params_for_project_snapshot();
        const std::array<lfs::core::TensorExecutionTarget, 3>
            mutating_queues{
                *training_queue_,
                *metrics_queue_,
                *callback_queue_,
            };
        const TrainingSnapshotCaptureRequest request{
            .iteration = capture_iteration,
            .snapshot_uuid = snapshot_uuid,
            .relaxed_host_memory_gate =
                write_kind == ProjectSnapshotWriteKind::Explicit,
            .release_host_memory = release_image_cache_for_snapshot(),
            .strategy = *strategy_,
            .params = checkpoint_params,
            .bilateral_grid = bilateral_grid_.get(),
            .ppisp = ppisp_.get(),
            .ppisp_controller_pool =
                controller_pool_for_save(
                    capture_iteration),
            .popspa_controller = popspa_controller_.is_initialized() ? &popspa_controller_ : nullptr,
            .popspa_optimizer = popspa_controller_.is_initialized() ? popspa_optimizer_.get() : nullptr,
            .calibration_correction = calibration_correction_.get(),
            .skybox = skybox_.get(),
            .capture_range = temporal_range_,
            .mutating_queues = mutating_queues,
        };
        auto prepared =
            project_snapshot_service_->prepare(request);
        if (!prepared)
            return refuse(prepared.error());

        {
            std::lock_guard lock(project_snapshot_mutex_);
            if (request_id && (last_failed_project_request_id_ >= request_id || last_completed_project_request_id_ >= request_id))
                return;
            last_project_writer_error_.clear();
            last_project_writer_typed_error_.reset();
        }
        prepared_project_snapshot_.emplace(
            std::move(*prepared));
        prepared_project_path_ = std::move(path);
        prepared_project_preview_png_ =
            std::move(preview_png);
        prepared_project_iteration_ =
            capture_iteration;
        prepared_project_request_id_ =
            request_id;
        prepared_project_write_kind_ =
            write_kind;
        prepared_project_base_commit_uuid_ =
            base_explicit_commit_uuid;
        prepared_project_autosave_sequence_ =
            autosave_sequence;
    }

    void Trainer::consume_requested_project_snapshot(
        const int iteration, const std::optional<std::uint64_t> only_request) {
        join_finished_project_writer();
        std::optional<std::filesystem::path>
            requested_project_path;
        std::vector<std::byte>
            requested_project_preview_png;
        std::uint64_t
            requested_project_request_id = 0;
        ProjectSnapshotWriteKind
            requested_project_write_kind =
                ProjectSnapshotWriteKind::
                    Explicit;
        lfs::core::Uuid
            requested_project_base_commit_uuid;
        std::uint64_t
            requested_project_autosave_sequence =
                0;
        {
            std::lock_guard lock(
                project_snapshot_mutex_);
            if (only_request && only_request != requested_project_request_id_)
                return;
            if (requested_project_path_) {
                requested_project_path =
                    std::move(
                        *requested_project_path_);
                requested_project_path_.reset();
                requested_project_preview_png =
                    std::move(
                        requested_project_preview_png_);
                requested_project_request_id =
                    requested_project_request_id_
                        .value_or(0);
                requested_project_request_id_
                    .reset();
                requested_project_write_kind =
                    std::exchange(
                        requested_project_write_kind_,
                        ProjectSnapshotWriteKind::
                            Explicit);
                requested_project_base_commit_uuid =
                    std::exchange(
                        requested_project_base_commit_uuid_,
                        lfs::core::Uuid{});
                requested_project_autosave_sequence =
                    std::exchange(
                        requested_project_autosave_sequence_,
                        0);
            }
        }
        if (requested_project_path) {
            if (requested_project_write_kind ==
                ProjectSnapshotWriteKind::
                    Autosave) {
                std::lock_guard lock(
                    project_snapshot_mutex_);
                fail_project_request_locked(
                    requested_project_request_id,
                    "Training-time autosave is light-only and does not capture a checkpoint");
                if (prestaged_project_request_id_ ==
                    requested_project_request_id) {
                    prestaged_project_chapters_.reset();
                    prestaged_project_request_id_ =
                        0;
                }
                LOG_INFO(
                    "Refusing training autosave checkpoint capture for request {}",
                    requested_project_request_id);
                return;
            }
            prepare_project_snapshot_at_safe_point(
                iteration, *requested_project_path,
                std::move(
                    requested_project_preview_png),
                requested_project_request_id,
                requested_project_write_kind,
                requested_project_base_commit_uuid,
                requested_project_autosave_sequence);
            capture_project_snapshot_at_safe_point(
                iteration);
        }
    }

    lfs::Result<std::filesystem::path>
    relocate_unreadable_trainer_default_project(
        const std::filesystem::path& destination,
        const lfs::Error& cause) {
        const auto unix_seconds =
            std::chrono::duration_cast<
                std::chrono::seconds>(
                std::chrono::system_clock::now()
                    .time_since_epoch())
                .count();
        auto aside = destination;
        aside += std::format(
            ".corrupt-{}", unix_seconds);
        std::error_code ec;
        lfs::core::native_fs::rename(
            destination, aside, ec);
        if (ec) {
            return lfs::from_std_error_code(
                ec,
                lfs::ErrorCode::Unavailable,
                lfs::ErrorDomain::IO,
                "rename unreadable trainer-default project aside",
                LFS_SOURCE_SITE_CURRENT());
        }
        LOG_WARN(
            "Unreadable trainer-default project renamed aside from {} to {}: {}",
            lfs::core::path_to_utf8(
                destination),
            lfs::core::path_to_utf8(aside),
            lfs::format_for_developer(cause));
        return aside;
    }

    void Trainer::capture_project_snapshot_at_safe_point(
        const int iteration) {
        if (!prepared_project_snapshot_)
            return;
        if (prepared_project_iteration_ != iteration) {
            LOG_WARN(
                "Prepared .licht snapshot iteration {} reached "
                "safe point {}; coalescing for the current state",
                prepared_project_iteration_, iteration);
        }

        std::shared_ptr<ProjectSnapshotChapters>
            chapters;
        {
            std::lock_guard lock(
                project_snapshot_mutex_);
            if (prepared_project_request_id_ == 0 && popspa_cli_project_chapters_ &&
                popspa_cli_project_chapters_->snapshot_uuid == prepared_project_snapshot_->snapshot_uuid()) {
                chapters = std::move(popspa_cli_project_chapters_);
            } else if (prestaged_project_request_id_ ==
                       prepared_project_request_id_) {
                chapters = std::move(
                    prestaged_project_chapters_);
                prestaged_project_request_id_ = 0;
            }
        }
        if (!chapters || !project_snapshot_service_) {
            const auto message = chapters ? "Snapshot service unavailable for the prepared request" : "Snapshot UUID was not reserved for the prepared request";
            LOG_ERROR("Cannot capture .licht snapshot: {}", message);
            queue_refused_save(save_hook_context(iteration, prepared_project_snapshot_->snapshot_uuid(), prepared_project_path_, chapters && chapters->standalone, prepared_project_write_kind_), message);
            std::lock_guard lock(
                project_snapshot_mutex_);
            if (requested_project_path_ && prepared_project_request_id_)
                supersede_project_request_locked(prepared_project_request_id_);
            else
                fail_project_request_locked(prepared_project_request_id_, message);
            clear_prepared_project_request();
            return;
        }
        const auto checkpoint_params =
            params_for_project_snapshot();
        const std::array<lfs::core::TensorExecutionTarget, 3>
            mutating_queues{
                *training_queue_,
                *metrics_queue_,
                *callback_queue_,
            };
        const auto snapshot_uuid =
            prepared_project_snapshot_->snapshot_uuid();
        if (chapters->snapshot_uuid !=
            snapshot_uuid) {
            LOG_ERROR(
                "Prepared GPU snapshot UUID does not match "
                "the pre-staged CPU chapters");
            queue_refused_save(save_hook_context(iteration, snapshot_uuid, prepared_project_path_, chapters->standalone, prepared_project_write_kind_), "Prepared GPU/CPU snapshot UUID mismatch");
            std::lock_guard lock(project_snapshot_mutex_);
            fail_project_request_locked(prepared_project_request_id_, "Prepared GPU/CPU snapshot UUID mismatch");
            clear_prepared_project_request();
            return;
        }
        auto cpu_state =
            std::make_shared<ProjectSnapshotCpuState>();
        auto extra_geometry =
            std::make_shared<StagedTrainingExtraGeometry>();
        const auto cpu_write_kind =
            prepared_project_write_kind_;
        TrainingSnapshotCaptureRequest request{
            .iteration = iteration,
            .snapshot_uuid = snapshot_uuid,
            .relaxed_host_memory_gate =
                cpu_write_kind == ProjectSnapshotWriteKind::Explicit,
            .release_host_memory = release_image_cache_for_snapshot(),
            .strategy = *strategy_,
            .params = checkpoint_params,
            .bilateral_grid = bilateral_grid_.get(),
            .ppisp = ppisp_.get(),
            .ppisp_controller_pool =
                controller_pool_for_save(iteration),
            .popspa_controller = popspa_controller_.is_initialized() ? &popspa_controller_ : nullptr,
            .popspa_optimizer = popspa_controller_.is_initialized() ? popspa_optimizer_.get() : nullptr,
            .calibration_correction = calibration_correction_.get(),
            .skybox = skybox_.get(),
            .capture_range = temporal_range_,
            .mutating_queues = mutating_queues,
            .capture_additional_cpu_state =
                [this, cpu_state, extra_geometry, chapters,
                 cpu_write_kind, iteration,
                 &checkpoint_params](
                    const lfs::core::Uuid&
                        captured_uuid)
                -> lfs::Result<
                    TrainingSnapshotCpuStateMetrics> {
                if (!scene_) {
                    return project_snapshot_error(
                        lfs::ErrorCode::
                            FailedPrecondition,
                        "Snapshot scene disappeared",
                        LFS_SOURCE_SITE_CURRENT());
                }
                if (extra_geometry->capture_error) {
                    return *extra_geometry->capture_error;
                }
                if (chapters->document_context) {
                    const auto& context =
                        *chapters->document_context;
                    auto parameters = context.parameters;
                    auto& active = checkpoint_params.optimization.strategy == "mcmc"   ? parameters.mcmc_current
                                   : checkpoint_params.optimization.strategy == "igs+" ? parameters.igs_current
                                                                                       : parameters.mrnf_current;
                    active.keep_all_checkpoints = checkpoint_params.optimization.keep_all_checkpoints;
                    return capture_project_snapshot_cpu_state(
                        *scene_, parameters,
                        captured_uuid, iteration,
                        *cpu_state,
                        context.selected_node_uuids,
                        extra_geometry->bindings);
                }
                if (cpu_write_kind ==
                    ProjectSnapshotWriteKind::Autosave) {
                    return project_snapshot_error(
                        lfs::ErrorCode::FailedPrecondition,
                        "Training autosave is missing live GUI project state",
                        LFS_SOURCE_SITE_CURRENT());
                }
                return capture_project_snapshot_cpu_state(
                    *scene_, checkpoint_params,
                    captured_uuid, iteration,
                    *cpu_state, {},
                    extra_geometry->bindings);
            },
        };

        request.safe_point_entered_at =
            std::chrono::steady_clock::now();
        publish_settled_model();
        // The saved cameras are the ones the splats are fitted to. Commit pose
        // refinement under a brief exclusive lock only when active; the
        // snapshot capture itself is strictly read-only on model/optimizer
        // tensors and only needs shared locks so the live Vulkan viewer never
        // locks out or blocks behind snapshot D2H streaming.
        if (pose_refinement_) {
            std::unique_lock pose_render_lock(render_mutex_);
            std::unique_lock pose_model_lock(model_access_mutex_);
            waitForModelReaders();
            pose_refinement_->commit();
        }
        std::shared_lock<std::shared_mutex> render_lock(render_mutex_);
        std::shared_lock<std::shared_mutex> model_lock(model_access_mutex_);
        std::shared_ptr<lfs::io::project::ProjectReader> effective_source_reader;
        bool has_effective_source_path = false;
        {
            std::lock_guard lock(project_snapshot_mutex_);
            extra_geometry->bindings =
                chapters->document_context ? chapters->document_context->payload_bindings
                                           : project_snapshot_payload_bindings_;
            effective_source_reader =
                chapters->document_context ? chapters->document_context->retained_source
                                           : retained_project_source_;
            if (retained_project_source_ && chapters->document_context && effective_source_reader &&
                normalize_project_path(retained_project_source_->path()) == normalize_project_path(effective_source_reader->path()) &&
                retained_project_source_->superblock().project_uuid == effective_source_reader->superblock().project_uuid &&
                retained_project_source_->commit().wallclock_unix_ns > effective_source_reader->commit().wallclock_unix_ns) {
                effective_source_reader = retained_project_source_;
            }
            has_effective_source_path =
                effective_source_reader != nullptr ||
                (chapters->document_context && chapters->document_context->source_path.has_value()) ||
                (!chapters->document_context &&
                 (lfs::core::native_fs::exists(prepared_project_path_) || headless_project_source_path_.has_value()));
        }
        if (scene_) {
            const lfs::io::project::CaptureOmitFilter omit_filter(*scene_, {});
            const auto training_uuid = scene_->getTrainingModelNodeUuid();
            const auto context_has_payload = [&](const std::string_view fourcc, const lfs::core::Uuid& instance_uuid) {
                if (!chapters->document_context) {
                    return false;
                }
                const auto& ctx = *chapters->document_context;
                if (fourcc == "SPLT") {
                    return std::ranges::any_of(ctx.splat_payloads, [&](const auto& entry) {
                        return entry.first == instance_uuid && entry.second != nullptr;
                    });
                }
                if (fourcc == "PCLD") {
                    return std::ranges::any_of(ctx.point_cloud_payloads, [&](const auto& entry) {
                        return entry.first == instance_uuid;
                    });
                }
                if (fourcc == "MESH") {
                    return std::ranges::any_of(ctx.mesh_payloads, [&](const auto& entry) {
                        return entry.first == instance_uuid;
                    });
                }
                return false;
            };
            const auto effective_source_has_chunk = [&](const lfs::io::project::Fourcc fourcc,
                                                        const lfs::core::Uuid& instance_uuid) {
                if (effective_source_reader) {
                    const auto* row = effective_source_reader->find(fourcc, instance_uuid);
                    return row != nullptr && row->is_live();
                }
                return has_effective_source_path;
            };
            for (const auto* node : scene_->getNodes()) {
                if (!node || omit_filter.omits(node->uuid) || node->uuid == training_uuid) {
                    continue;
                }
                const bool geometry =
                    node->type == lfs::core::NodeType::SPLAT ||
                    node->type == lfs::core::NodeType::POINTCLOUD ||
                    node->type == lfs::core::NodeType::MESH;
                if (!geometry) {
                    continue;
                }
                const auto existing_binding = extra_geometry->bindings.find(node->uuid);
                lfs::core::Uuid target_uuid = node->uuid;
                if (existing_binding != extra_geometry->bindings.end()) {
                    const auto& fourcc = existing_binding->second.fourcc;
                    if (fourcc != "SPLT" && fourcc != "PCLD" && fourcc != "MESH") {
                        continue;
                    }
                    target_uuid = existing_binding->second.instance_uuid;
                    const auto fourcc_tag = fourcc == "SPLT"   ? lfs::io::project::FOURCC_SPLT
                                            : fourcc == "PCLD" ? lfs::io::project::FOURCC_PCLD
                                                               : lfs::io::project::FOURCC_MESH;
                    if (context_has_payload(fourcc, target_uuid) ||
                        effective_source_has_chunk(fourcc_tag, target_uuid)) {
                        continue;
                    }
                }
                if (node->type == lfs::core::NodeType::SPLAT) {
                    std::unique_ptr<lfs::core::SplatData> extracted_model;
                    const lfs::core::SplatData* model = node->model.get();
                    if (!model) {
                        extracted_model = scene_->extractConsolidatedNodeModel(node->uuid);
                        model = extracted_model.get();
                    }
                    if (!model) {
                        extra_geometry->capture_error = project_snapshot_error(
                            lfs::ErrorCode::DataLoss,
                            std::format("Splat node '{}' ({}) has no resident model for snapshot capture",
                                        node->name, node->uuid.to_string()),
                            LFS_SOURCE_SITE_CURRENT());
                        break;
                    }
                    auto captured = lfs::io::project::SplatChapterPayload::capture(
                        *model, lfs::io::project::SplatSourceKind::Generated, false);
                    if (!captured) {
                        extra_geometry->capture_error = std::move(captured).error().with_context(
                            "capture extra scene splat for training snapshot",
                            LFS_SOURCE_SITE_CURRENT());
                        break;
                    }
                    if (existing_binding == extra_geometry->bindings.end()) {
                        extra_geometry->bindings.emplace(
                            node->uuid,
                            lfs::io::project::PayloadBinding{
                                .fourcc = "SPLT",
                                .instance_uuid = target_uuid,
                                .reference_uuid = std::nullopt,
                                .source_kind = "generated",
                            });
                    }
                    extra_geometry->splats.push_back({
                        .uuid = target_uuid,
                        .payload = std::make_shared<const lfs::io::project::SplatChapterPayload>(
                            std::move(*captured)),
                        .is_skybox_background = lfs::core::is_skybox_background_node_name(node->name),
                    });
                } else if (node->type == lfs::core::NodeType::POINTCLOUD) {
                    if (!node->point_cloud) {
                        extra_geometry->capture_error = project_snapshot_error(
                            lfs::ErrorCode::DataLoss,
                            std::format("Point cloud node '{}' ({}) has no resident payload for snapshot capture",
                                        node->name, node->uuid.to_string()),
                            LFS_SOURCE_SITE_CURRENT());
                        break;
                    }
                    if (existing_binding == extra_geometry->bindings.end()) {
                        extra_geometry->bindings.emplace(
                            node->uuid,
                            lfs::io::project::PayloadBinding{
                                .fourcc = "PCLD",
                                .instance_uuid = target_uuid,
                                .reference_uuid = std::nullopt,
                                .source_kind = "pointcloud",
                            });
                    }
                    extra_geometry->point_clouds.emplace_back(
                        target_uuid, lfs::io::project::PointCloudPayload::capture(*node->point_cloud));
                } else {
                    if (!node->mesh) {
                        extra_geometry->capture_error = project_snapshot_error(
                            lfs::ErrorCode::DataLoss,
                            std::format("Mesh node '{}' ({}) has no resident payload for snapshot capture",
                                        node->name, node->uuid.to_string()),
                            LFS_SOURCE_SITE_CURRENT());
                        break;
                    }
                    if (existing_binding == extra_geometry->bindings.end()) {
                        extra_geometry->bindings.emplace(
                            node->uuid,
                            lfs::io::project::PayloadBinding{
                                .fourcc = "MESH",
                                .instance_uuid = target_uuid,
                                .reference_uuid = std::nullopt,
                                .source_kind = "mesh",
                            });
                    }
                    extra_geometry->meshes.emplace_back(
                        target_uuid, lfs::io::project::MeshPayload(node->mesh));
                }
            }
        }
        const bool headless_default_skybox_view =
            skybox_active() &&
            skybox_ && !skybox_->is_closed_black();
        const bool captured_model_antialiased =
            strategy_ && strategy_->get_model().is_antialiased();
        std::shared_ptr<lfs::io::project::SplatChapterPayload> skybox_shell_payload;
        if (checkpoint_params.optimization.export_sky_shell && headless_default_skybox_view &&
            !chapters->document_context && strategy_) {
            if (const auto snap = skybox_snapshot();
                snap && lfs::core::skybox_snapshot_is_non_black(*snap)) {
                if (auto shell = lfs::core::build_skybox_shell_splat_data(
                        *snap, &strategy_->get_model(), export_shell_options())) {
                    if (auto captured = lfs::io::project::SplatChapterPayload::capture(
                            *shell, lfs::io::project::SplatSourceKind::Generated, false)) {
                        skybox_shell_payload =
                            std::make_shared<lfs::io::project::SplatChapterPayload>(std::move(*captured));
                    } else {
                        LOG_WARN("Skybox background shell capture failed: {}",
                                 lfs::format_for_developer(captured.error()));
                    }
                }
            }
        }
        auto prepared =
            std::move(*prepared_project_snapshot_);
        prepared_project_snapshot_.reset();
        auto pending =
            project_snapshot_service_->capture(
                std::move(prepared), request);
        render_lock.unlock();
        model_lock.unlock();

        const auto path =
            std::move(prepared_project_path_);
        auto preview_png =
            std::move(
                prepared_project_preview_png_);
        const auto request_id =
            std::exchange(
                prepared_project_request_id_,
                0);
        const auto write_kind =
            std::exchange(
                prepared_project_write_kind_,
                ProjectSnapshotWriteKind::
                    Explicit);
        const auto base_explicit_commit_uuid =
            std::exchange(
                prepared_project_base_commit_uuid_,
                lfs::core::Uuid{});
        const auto autosave_sequence =
            std::exchange(
                prepared_project_autosave_sequence_,
                0);
        prepared_project_iteration_ = 0;
        if (!pending || cpu_state->snapshot_uuid != snapshot_uuid || cpu_state->iteration != iteration) {
            const auto error = !pending ? pending.error() : project_snapshot_error(lfs::ErrorCode::ContractViolation, "Snapshot CPU-state UUID/iteration proof failed", LFS_SOURCE_SITE_CURRENT());
            const auto message = lfs::format_for_developer(error);
            const bool may_replan = error.code() == lfs::ErrorCode::FailedPrecondition &&
                                    error.retryability() == lfs::Retryability::Retryable &&
                                    !chapters->layout_replan_used && !chapters->standalone &&
                                    is_running_.load(std::memory_order_acquire) && !saving_model_.load(std::memory_order_acquire) &&
                                    !stop_requested_.load(std::memory_order_acquire) &&
                                    pending_snapshot_finish_reason_ == lfs::io::project::TrainingFinishReason::None;
            bool requeued = false;
            {
                std::lock_guard lock(project_snapshot_mutex_);
                const bool terminal = request_id && (last_completed_project_request_id_ >= request_id || last_failed_project_request_id_ >= request_id);
                if (may_replan && !terminal && !requested_project_path_) {
                    chapters->layout_replan_used = true;
                    requested_project_path_ = path;
                    requested_project_preview_png_ = std::move(preview_png);
                    requested_project_request_id_ = request_id;
                    requested_project_write_kind_ = write_kind;
                    requested_project_base_commit_uuid_ = base_explicit_commit_uuid;
                    requested_project_autosave_sequence_ = autosave_sequence;
                    prestaged_project_chapters_ = chapters;
                    prestaged_project_request_id_ = request_id;
                    requeued = true;
                } else if (requested_project_path_ && request_id) {
                    supersede_project_request_locked(request_id);
                } else {
                    fail_project_request_locked(request_id, message, error);
                }
            }
            if (requeued) {
                LOG_WARN("Replanning .licht snapshot once at iteration {}: {}", iteration, message);
                return;
            }
            LOG_ERROR("Failed to capture .licht training snapshot at iteration {}: {}", iteration, message);
            queue_refused_save(save_hook_context(iteration, snapshot_uuid, path, chapters->standalone, write_kind), save_error_text(error));
            return;
        }

        if (training_ops_ != nullptr && training_ops_->photometric != nullptr)
            training_ops_->photometric->shrink_to_required(photo_saved_);

        std::optional<std::filesystem::path> headless_source_path;
        std::shared_ptr<lfs::io::project::ProjectReader> retained_source;
        {
            std::lock_guard lock(
                project_snapshot_mutex_);
            headless_source_path = headless_project_source_path_;
            project_step_regression_
                .arm_after_snapshot(iteration);
            retained_source = retained_project_source_;
        }
        // Before the writer starts, which queues the save's end once it is written.
        const auto save_ctx =
            save_hook_context(iteration, snapshot_uuid, path, chapters->standalone, write_kind);
        ControlBoundary::instance().notify(ControlHook::SaveStart, save_ctx);

        project_writer_done_.store(
            false, std::memory_order_release);
        project_writer_in_flight_.store(
            true, std::memory_order_release);
        lfs::diagnostics::VramProfiler::instance().mark("save");

        try {
            project_writer_thread_ = std::jthread(
                [this, path, chapters, cpu_state, headless_source_path,
                 request_id, write_kind, save_ctx,
                 base_explicit_commit_uuid,
                 autosave_sequence,
                 retained_source,
                 keep_all_checkpoints = checkpoint_params.optimization.keep_all_checkpoints,
                 export_sky_shell = checkpoint_params.optimization.export_sky_shell,
                 headless_default_skybox_view,
                 captured_model_antialiased,
                 skybox_shell_payload,
                 extra_geometry,
                 recovery_session =
                     recovery_session_,
                 preview_png =
                     std::move(preview_png),
                 pending = std::move(*pending)](
                    std::stop_token) mutable {
#if defined(__linux__)
                    const int current_priority =
                        getpriority(PRIO_PROCESS, 0);
                    const int background_priority =
                        std::max(current_priority, 10);
                    if (background_priority >
                        current_priority) {
                        static_cast<void>(setpriority(
                            PRIO_PROCESS, 0,
                            background_priority));
                    }
#endif
                    const auto save_began = std::chrono::steady_clock::now();
                    std::uint64_t written_generation = 0;
                    auto writer_result =
                        [&]()
                        -> lfs::Result<
                            TrainingSnapshotPauseMetrics> {
                        if (path.empty()) {
                            return project_snapshot_error(
                                lfs::ErrorCode::
                                    FailedPrecondition,
                                "No project destination is bound for this trainer",
                                LFS_SOURCE_SITE_CURRENT());
                        }
                        if (auto materialized =
                                materialize_project_snapshot_cpu_chapters(
                                    std::move(*cpu_state),
                                    *chapters);
                            !materialized) {
                            return std::move(materialized)
                                .error()
                                .with_context(
                                    "materialize captured project CPU chapters",
                                    LFS_SOURCE_SITE_CURRENT());
                        }
                        auto captured = pending.wait();
                        if (!captured) {
                            return std::move(captured)
                                .error()
                                .with_context(
                                    "drain captured training snapshot",
                                    LFS_SOURCE_SITE_CURRENT());
                        }
                        if (!captured->metrics
                                 .consistency_proven ||
                            captured->snapshot_uuid !=
                                chapters
                                    ->snapshot_uuid ||
                            captured->iteration !=
                                chapters->iteration ||
                            !captured
                                 ->checkpoint_bytes) {
                            return project_snapshot_error(
                                lfs::ErrorCode::
                                    ContractViolation,
                                "Captured CKPT and CPU chapter stamps disagree",
                                LFS_SOURCE_SITE_CURRENT());
                        }

                        std::error_code ec;
                        if (!path.parent_path()
                                 .empty()) {
                            lfs::core::native_fs::
                                create_directories(
                                    path.parent_path(),
                                    ec);
                        }
                        if (ec) {
                            return lfs::from_std_error_code(
                                ec,
                                lfs::ErrorCode::
                                    Unavailable,
                                lfs::ErrorDomain::IO,
                                "create training project snapshot directory",
                                LFS_SOURCE_SITE_CURRENT());
                        }

                        std::optional<
                            lfs::io::project::
                                ProjectDocument>
                            document;
                        const auto* const
                            document_context =
                                chapters
                                        ->document_context
                                    ? &*chapters
                                            ->document_context
                                    : nullptr;
                        std::optional<
                            std::filesystem::path>
                            source_path;
                        bool adopt_container_identity =
                            false;
                        if (document_context &&
                            document_context
                                ->source_path) {
                            source_path =
                                *document_context
                                     ->source_path;
                        } else if (
                            !document_context &&
                            lfs::core::native_fs::exists(
                                path)) {
                            source_path = path;
                        } else if (!document_context && headless_source_path) {
                            source_path = headless_source_path;
                        }
                        auto retained_reader = document_context ? document_context->retained_source : retained_source;
                        if (retained_source && document_context && retained_reader &&
                            normalize_project_path(retained_source->path()) == normalize_project_path(retained_reader->path()) &&
                            retained_source->superblock().project_uuid == retained_reader->superblock().project_uuid &&
                            retained_source->commit().wallclock_unix_ns > retained_reader->commit().wallclock_unix_ns)
                            retained_reader = retained_source;
                        if (retained_reader)
                            source_path = retained_reader->path();
                        // A standalone file of a run with a project is a Save As,
                        // which replaces its destination: keep a file that
                        // appeared after this iteration was requested.
                        if (chapters->standalone && lfs::core::native_fs::exists(path)) {
                            return project_snapshot_error(
                                lfs::ErrorCode::AlreadyExists,
                                "The standalone project file already exists",
                                LFS_SOURCE_SITE_CURRENT());
                        }
                        // A redirected recovery save does not merge into or own
                        // the original master. Its owner keeps staging alive.
                        if (!document_context && recovery_session && !recovery_session->writer_lock().owns(path)) {
                            recovery_session.reset();
                        }
                        bool save_as =
                            !source_path &&
                            lfs::core::native_fs::exists(
                                path);
                        const auto create_fresh_document =
                            [&]()
                            -> lfs::Result<void> {
                            const auto created_ns =
                                static_cast<std::uint64_t>(
                                    std::chrono::
                                        duration_cast<
                                            std::chrono::
                                                nanoseconds>(
                                            std::chrono::
                                                system_clock::
                                                    now()
                                                        .time_since_epoch())
                                            .count());
                            auto created =
                                lfs::io::project::
                                    ProjectDocument::create(
                                        document_context
                                            ? document_context
                                                  ->project_uuid
                                        : chapters->standalone
                                            ? lfs::core::generate_uuid_v4()
                                            : project_uuid_,
                                        created_ns);
                            if (!created) {
                                return lfs::Status::failure(
                                    std::move(created)
                                        .error()
                                        .with_context(
                                            "create training project snapshot document",
                                            LFS_SOURCE_SITE_CURRENT()));
                            }
                            document.emplace(
                                std::move(*created));
                            return {};
                        };
                        if (source_path) {
                            auto opened =
                                lfs::io::project::
                                    ProjectDocument::open(
                                        *source_path,
                                        {
                                            .reader = {},
                                            .geometry = {},
                                            .defer_geometry_payloads =
                                                true,
                                            .retained_source = retained_reader.get(),
                                        });
                            if (!opened) {
                                if (stale_trainer_default_recovery(
                                        adopt_container_identity,
                                        true,
                                        std::nullopt) ==
                                    StaleTrainerDefaultRecovery::
                                        RelocateAndFirstSave) {
                                    if (auto relocated =
                                            relocate_unreadable_trainer_default_project(
                                                path,
                                                opened.error());
                                        !relocated) {
                                        return std::move(
                                                   opened)
                                            .error()
                                            .with_context(
                                                "open training project for snapshot append",
                                                LFS_SOURCE_SITE_CURRENT());
                                    }
                                    source_path.reset();
                                    adopt_container_identity =
                                        false;
                                    save_as = false;
                                } else {
                                    return std::move(
                                               opened)
                                        .error()
                                        .with_context(
                                            "open training project for snapshot append",
                                            LFS_SOURCE_SITE_CURRENT());
                                }
                            } else {
                                save_as =
                                    normalize_project_path(*source_path) !=
                                    normalize_project_path(path);
                                document.emplace(
                                    std::move(*opened));
                            }
                        }
                        bool created_fresh_document = false;
                        if (!document) {
                            if (auto created =
                                    create_fresh_document();
                                !created) {
                                return std::move(created)
                                    .error();
                            }
                            created_fresh_document = true;
                        }

                        if (!document_context && save_as && headless_source_path) {
                            // Save As carries DSRC lazily. Reject broken manifests
                            // before publication, and bind the effective dataset
                            // relative to the new project rather than the source.
                            auto manifest = document->parameters().embedded_dataset();
                            if (!manifest) {
                                return std::move(manifest).error();
                            }
                            if (*manifest) {
                                for (const auto& entry : (*manifest)->entries) {
                                    const auto* row = document->source_reader()->find(
                                        lfs::io::project::FOURCC_DSRC, entry.chunk_uuid);
                                    if (!row || !row->is_live() || row->uncompressed_bytes != entry.bytes) {
                                        return project_snapshot_error(
                                            lfs::ErrorCode::DataLoss,
                                            "Embedded dataset manifest has a missing or incorrectly sized DSRC payload",
                                            LFS_SOURCE_SITE_CURRENT());
                                    }
                                }
                            }
                            auto existing = document->project().dataset_reference();
                            if (!existing) {
                                return std::move(existing).error();
                            }
                            const auto dataset_ref_path =
                                lfs::io::is_dataset_manifest_file(chapters->parameters.dataset.data_path)
                                    ? lfs::io::resolve_dataset_root(chapters->parameters.dataset.data_path)
                                    : chapters->parameters.dataset.data_path;
                            auto reference = lfs::io::project::upsert_path_reference(
                                document->edit_references(), path.parent_path(),
                                dataset_ref_path,
                                "dataset", "dataset", *existing);
                            if (!reference) {
                                return std::move(reference).error();
                            }
                            if (auto bound = document->edit_project().set_dataset_reference(*reference); !bound) {
                                return std::move(bound).error();
                            }
                        }

                        const auto stage_snapshot_chapters =
                            [&](lfs::io::project::
                                    ProjectDocument*
                                        previous)
                            -> lfs::Result<void> {
                            if (document_context) {
                                std::optional<
                                    lfs::core::Uuid>
                                    container_uuid;
                                std::optional<
                                    std::uint64_t>
                                    container_created_at;
                                if (adopt_container_identity) {
                                    container_uuid =
                                        document
                                            ->project_uuid();
                                    auto created_at =
                                        document
                                            ->project()
                                            .created_at_unix_ns();
                                    if (!created_at) {
                                        return lfs::Status::failure(
                                            std::move(
                                                created_at)
                                                .error()
                                                .with_context(
                                                    "read destination container created_at",
                                                    LFS_SOURCE_SITE_CURRENT()));
                                    }
                                    container_created_at =
                                        *created_at;
                                }
                                document->edit_project() =
                                    document_context
                                        ->project;
                                if (adopt_container_identity) {
                                    if (auto restored =
                                            document
                                                ->edit_project()
                                                .set_project_uuid(
                                                    *container_uuid);
                                        !restored) {
                                        return lfs::Status::failure(
                                            std::move(
                                                restored)
                                                .error()
                                                .with_context(
                                                    "restore destination container project uuid",
                                                    LFS_SOURCE_SITE_CURRENT()));
                                    }
                                    if (auto restored =
                                            document
                                                ->edit_project()
                                                .set_created_at_unix_ns(
                                                    *container_created_at);
                                        !restored) {
                                        return lfs::Status::failure(
                                            std::move(
                                                restored)
                                                .error()
                                                .with_context(
                                                    "restore destination container created_at",
                                                    LFS_SOURCE_SITE_CURRENT()));
                                    }
                                }
                                document->edit_references() =
                                    document_context
                                        ->references;
                                document->edit_gui_layout() =
                                    document_context
                                        ->gui_layout;
                                document->edit_view() =
                                    document_context
                                        ->view;
                                document->edit_shaders() = document_context->shaders;
                                for (const auto& [asset, source] : document_context->camera_mask_sources) {
                                    auto shared = source->share();
                                    if (!shared)
                                        return lfs::Status::failure(std::move(shared).error());
                                    if (auto stored = document->set_dataset_source(asset, std::move(*shared)); !stored)
                                        return lfs::Status::failure(std::move(stored).error());
                                }
                                document->edit_editor() =
                                    document_context
                                        ->editor;
                                document->edit_sequencer() =
                                    document_context
                                        ->sequencer;
                                document->edit_nodes() =
                                    document_context
                                        ->nodes;
                                document->edit_metrics() =
                                    document_context
                                        ->metrics;
                            } else {
                                if (headless_default_skybox_view && !skybox_shell_payload) {
                                    if (auto s = stage_headless_skybox_view_default(*document, !export_sky_shell); !s)
                                        return s;
                                }
                                if (created_fresh_document && captured_model_antialiased) {
                                    if (auto s = document->edit_view().dom().set("render_settings.mip_filter", true); !s)
                                        return lfs::Status::failure(std::move(s).error().with_context(
                                            "stage default headless view mip_filter", LFS_SOURCE_SITE_CURRENT()));
                                }
                            }
                            if (previous) {
                                document->edit_scene_graph() =
                                    std::move(
                                        previous
                                            ->edit_scene_graph());
                                document->edit_selection() =
                                    std::move(
                                        previous
                                            ->edit_selection());
                            } else {
                                document->edit_scene_graph() =
                                    std::move(
                                        chapters
                                            ->scene_graph);
                                document->edit_selection() =
                                    std::move(
                                        chapters
                                            ->selection);
                            }
                            if (document_context) {
                                for (const auto& [uuid, payload] : document_context->splat_payloads) {
                                    if (payload) {
                                        if (auto stored = document->set_splat(uuid, *payload); !stored)
                                            return stored;
                                    }
                                }
                                for (const auto& [uuid, payload] : document_context->point_cloud_payloads) {
                                    if (auto stored = document->set_point_cloud(uuid, payload); !stored)
                                        return stored;
                                }
                                for (const auto& [uuid, payload] : document_context->mesh_payloads) {
                                    if (auto stored = document->set_mesh(uuid, payload); !stored)
                                        return stored;
                                }
                            }
                            if (extra_geometry) {
                                for (const auto& entry : extra_geometry->splats) {
                                    if (entry.payload) {
                                        if (auto stored = document->set_splat(entry.uuid, *entry.payload); !stored)
                                            return stored;
                                        if (auto meta = stage_embedded_geometry_metadata(
                                                *document, entry.uuid, "SPLT",
                                                entry.is_skybox_background
                                                    ? "generated skybox background shell"
                                                    : "project-owned scene payload");
                                            !meta)
                                            return meta;
                                    }
                                }
                                for (const auto& [uuid, payload] : extra_geometry->point_clouds) {
                                    if (auto stored = document->set_point_cloud(uuid, payload); !stored)
                                        return stored;
                                    if (auto meta = stage_embedded_geometry_metadata(
                                            *document, uuid, "PCLD", "project-owned scene payload");
                                        !meta)
                                        return meta;
                                }
                                for (const auto& [uuid, payload] : extra_geometry->meshes) {
                                    if (auto stored = document->set_mesh(uuid, payload); !stored)
                                        return stored;
                                    if (auto meta = stage_embedded_geometry_metadata(
                                            *document, uuid, "MESH", "project-owned scene payload");
                                        !meta)
                                        return meta;
                                }
                            }
                            if (skybox_shell_payload) {
                                if (auto s = stage_skybox_background_node(*document, *skybox_shell_payload); !s)
                                    return s;
                            }
                            document
                                ->remove_geometry_payloads_not_bound_by_scene();
                            for (const auto& [uuid, volume] : chapters->collisions) {
                                if (auto stored = document->set_collision(uuid, volume); !stored)
                                    return stored;
                            }
                            if (auto synced =
                                    lfs::io::project::sync_sfm_observations(
                                        *document,
                                        chapters->sfm_observation_cameras);
                                !synced) {
                                return synced;
                            }
                            auto params_status =
                                document
                                    ->edit_parameters()
                                    .set_snapshot(
                                        chapters
                                            ->parameters);
                            if (!params_status) {
                                return lfs::Status::failure(
                                    std::move(
                                        params_status)
                                        .error()
                                        .with_context(
                                            "stage project parameter snapshot",
                                            LFS_SOURCE_SITE_CURRENT()));
                            }
                            auto bytes = captured->checkpoint_bytes->mapped_data();
                            if (!bytes) {
                                return lfs::Status::failure(
                                    std::move(bytes).error().with_context(
                                        "map captured CKPT bytes",
                                        LFS_SOURCE_SITE_CURRENT()));
                            }
                            auto lazy =
                                lfs::io::project::
                                    LazyChunkValue::from_owned(
                                        captured->checkpoint_bytes,
                                        *bytes,
                                        captured->snapshot_uuid);
                            if (!lazy) {
                                return lfs::Status::failure(
                                    std::move(lazy)
                                        .error()
                                        .with_context(
                                            "share captured CKPT bytes",
                                            LFS_SOURCE_SITE_CURRENT()));
                            }
                            auto checkpoint_status =
                                document->set_checkpoint(
                                    captured
                                        ->snapshot_uuid,
                                    std::move(*lazy));
                            if (!checkpoint_status) {
                                return lfs::Status::failure(
                                    std::move(
                                        checkpoint_status)
                                        .error()
                                        .with_context(
                                            "bind captured CKPT chapter",
                                            LFS_SOURCE_SITE_CURRENT()));
                            }
                            return {};
                        };
                        if (auto staged =
                                stage_snapshot_chapters(
                                    nullptr);
                            !staged) {
                            return std::move(staged)
                                .error();
                        }
                        // A standalone file holds only this iteration's checkpoint.
                        std::vector<lfs::core::Uuid> earlier_checkpoints;
                        if (chapters->standalone) {
                            for (const auto& uuid : document->checkpoint_uuids()) {
                                if (uuid != captured->snapshot_uuid && document->remove_checkpoint(uuid))
                                    earlier_checkpoints.push_back(uuid);
                            }
                        }
                        const auto* source_reader =
                            document->source_reader();
                        const bool has_existing_preview =
                            source_reader &&
                            source_reader->preview().has_value();
                        if (preview_png.empty() &&
                            !has_existing_preview) {
                            if (const auto first =
                                    lfs::io::project::
                                        first_dataset_image(
                                            chapters
                                                ->parameters
                                                .dataset)) {
                                auto encoded =
                                    lfs::io::project::
                                        dataset_preview_png(
                                            *first);
                                if (encoded) {
                                    preview_png =
                                        std::move(*encoded);
                                } else {
                                    LOG_WARN(
                                        "Could not encode dataset image as project preview: {}",
                                        lfs::format_for_developer(
                                            encoded.error()));
                                }
                            }
                        }

                        const auto wallclock_ns =
                            static_cast<std::uint64_t>(
                                std::chrono::
                                    duration_cast<
                                        std::chrono::
                                            nanoseconds>(
                                        std::chrono::
                                            system_clock::
                                                now()
                                                    .time_since_epoch())
                                        .count());
                        const lfs::io::project::
                            ProjectDocumentSaveOptions
                                save_options{
                                    .commit =
                                        {
                                            .kind =
                                                document_context
                                                    ? document_context
                                                          ->durable_commit_kind
                                                    : (recovery_session
                                                           ? lfs::io::project::
                                                                 CommitKind::Recovered
                                                           : lfs::io::project::
                                                                 CommitKind::Explicit),
                                            .commit_uuid =
                                                lfs::core::
                                                    generate_uuid_v4(),
                                            .snapshot_uuid =
                                                captured
                                                    ->snapshot_uuid,
                                            .wallclock_unix_ns =
                                                wallclock_ns,
                                            .extra_reader_capabilities =
                                                {},
                                            .extra_writer_capabilities =
                                                {},
                                        },
                                    .file_uuid =
                                        lfs::core::
                                            generate_uuid_v4(),
                                    .save_as_project_uuid =
                                        document_context
                                            ? document_context
                                                  ->save_as_project_uuid
                                        : chapters->standalone
                                            ? lfs::core::generate_uuid_v4()
                                            : (headless_source_path && save_as ? project_uuid_ : lfs::core::Uuid{}),
                                    .save_as_excluded_checkpoints = std::move(earlier_checkpoints),
                                    .allow_existing_destination_replacement =
                                        document_context &&
                                        document_context
                                            ->allow_existing_destination_replacement,
                                    .preview_png =
                                        std::span<
                                            const std::byte>(
                                            preview_png),
                                    .writer_lock_lease =
                                        document_context &&
                                                document_context
                                                    ->writer_lock_lease
                                            ? document_context
                                                  ->writer_lock_lease
                                            : (recovery_session
                                                   ? std::optional{
                                                         recovery_session
                                                             ->writer_lock()}
                                                   : std::nullopt),
                                    .writer_lock_wait = std::chrono::seconds(30),
                                    .keep_all_checkpoints = keep_all_checkpoints,
                                };
                        const auto save_snapshot =
                            [&]()
                            -> lfs::Result<
                                lfs::io::project::
                                    ProjectDocumentSaveReport> {
                            if (write_kind ==
                                ProjectSnapshotWriteKind::
                                    Autosave) {
                                if (save_as) {
                                    return lfs::Result<
                                        lfs::io::project::
                                            ProjectDocumentSaveReport>{
                                        project_snapshot_error(
                                            lfs::ErrorCode::
                                                FailedPrecondition,
                                            "Training autosave source differs from its bound master",
                                            LFS_SOURCE_SITE_CURRENT())};
                                }
                                return document
                                    ->save_autosave(
                                        lfs::io::project::
                                            autosave_sidecar_path(
                                                path),
                                        lfs::io::project::
                                            ProjectDocumentAutosaveOptions{
                                                .file_uuid =
                                                    lfs::core::
                                                        generate_uuid_v4(),
                                                .base_explicit_commit_uuid =
                                                    base_explicit_commit_uuid,
                                                .autosave_sequence =
                                                    autosave_sequence,
                                                .snapshot_uuid =
                                                    captured
                                                        ->snapshot_uuid,
                                                .index_compression =
                                                    lfs::io::project::
                                                        IndexCompression::
                                                            Zstd,
                                                .disk_reserve_bytes =
                                                    64ull *
                                                    1024 *
                                                    1024,
                                                .boundary_observer =
                                                    {},
                                            });
                            }
                            return save_as
                                       ? document
                                             ->save_as(
                                                 path,
                                                 save_options)
                                       : document->save(
                                             path,
                                             save_options);
                        };
                        auto saved = save_snapshot();
                        if (!saved && !retained_reader &&
                            stale_trainer_default_recovery(
                                adopt_container_identity,
                                false,
                                saved.error().code()) ==
                                StaleTrainerDefaultRecovery::
                                    RelocateAndFirstSave) {
                            if (auto relocated =
                                    relocate_unreadable_trainer_default_project(
                                        path,
                                        saved.error());
                                !relocated) {
                                return std::move(saved)
                                    .error()
                                    .with_context(
                                        "append captured training project generation",
                                        LFS_SOURCE_SITE_CURRENT());
                            }
                            source_path.reset();
                            adopt_container_identity =
                                false;
                            save_as = false;
                            auto previous =
                                std::move(document);
                            if (auto created =
                                    create_fresh_document();
                                !created) {
                                return std::move(created)
                                    .error();
                            }
                            if (auto staged =
                                    stage_snapshot_chapters(
                                        previous
                                            ? &*previous
                                            : nullptr);
                                !staged) {
                                return std::move(staged)
                                    .error();
                            }
                            saved = save_snapshot();
                        }
                        if (!saved) {
                            return std::move(saved)
                                .error()
                                .with_context(
                                    "append captured training project generation",
                                    LFS_SOURCE_SITE_CURRENT());
                        }
                        if (write_kind ==
                            ProjectSnapshotWriteKind::
                                Explicit) {
                            const bool gui_retains_lock =
                                document_context &&
                                document_context
                                    ->writer_lock_lease
                                    .has_value();
                            if (recovery_session) {
                                if (auto released =
                                        recovery_session
                                            ->release();
                                    !released) {
                                    if (recovery_session
                                            ->document_attached() &&
                                        released.error().code() ==
                                            lfs::ErrorCode::
                                                FailedPrecondition) {
                                        LOG_DEBUG(
                                            "Training recovery merge is durable; the headless document owner retains staging cleanup for {}",
                                            lfs::core::
                                                path_to_utf8(
                                                    path));
                                    } else {
                                        LOG_WARN(
                                            "Training recovery merge is durable, but recovery staging cleanup failed for {}: {}",
                                            lfs::core::
                                                path_to_utf8(
                                                    path),
                                            lfs::format_for_developer(
                                                released.error()));
                                    }
                                }
                                const std::lock_guard lock(
                                    project_snapshot_mutex_);
                                recovery_session_.reset();
                            }
                            if (!gui_retains_lock) {
                                if (auto removed =
                                        lfs::io::project::
                                            remove_autosave_artifacts(
                                                path);
                                    !removed) {
                                    LOG_WARN(
                                        "Explicit training project save is durable, but autosave cleanup failed for {}: {}",
                                        lfs::core::
                                            path_to_utf8(
                                                path),
                                        lfs::format_for_developer(
                                            removed.error()));
                                }
                            }
                        }
                        if (write_kind != ProjectSnapshotWriteKind::Autosave && document->source_reader() &&
                            !chapters->standalone) {
                            std::lock_guard lock(project_snapshot_mutex_);
                            // An explicit export to another path must not change
                            // the source of subsequent saves to the bound project.
                            if (!live_project_path_ ||
                                normalize_project_path(*live_project_path_) == normalize_project_path(path))
                                retained_project_source_ = std::make_shared<lfs::io::project::ProjectReader>(document->source_reader()->share());
                        }
                        written_generation = saved->generation;
                        LOG_INFO(
                            "Background .licht {} complete: {} "
                            "generation={} snapshot={} rewritten={} "
                            "reused={} final_drain={:.3f}ms",
                            write_kind ==
                                    ProjectSnapshotWriteKind::
                                        Autosave
                                ? "autosave"
                            : saved->rewrote_container ? "rewrite"
                                                       : "append",
                            lfs::core::path_to_utf8(
                                path),
                            saved->generation,
                            saved->snapshot_uuid
                                .to_string(),
                            saved->rewritten_chunks,
                            saved->reused_chunks,
                            captured->metrics
                                .final_drain_ms);
                        return captured->metrics;
                    }();

                    const auto save_end = ended_save(
                        save_ctx, writer_result.has_value(),
                        writer_result ? std::string{} : save_error_text(writer_result.error()),
                        written_generation, path, save_began);
                    {
                        std::lock_guard lock(
                            project_snapshot_mutex_);
                        // A standalone file is not the project being trained.
                        if (!chapters->standalone) {
                            last_project_snapshot_path_ = path;
                            writer_failed_before_publish_ = !writer_result && written_generation == 0;
                        }
                        if (writer_result) {
                            if (scheduled_save_ && scheduled_save_->request_id == request_id)
                                scheduled_save_.reset();
                            if (!request_id || last_failed_project_request_id_ < request_id) {
                                last_project_writer_error_.clear();
                                last_project_writer_typed_error_.reset();
                            }
                            if (last_failed_project_request_id_ < request_id)
                                last_completed_project_request_id_ = std::max(last_completed_project_request_id_, request_id);
                            last_completed_was_autosave_ =
                                write_kind ==
                                ProjectSnapshotWriteKind::
                                    Autosave;
                            if (last_completed_was_autosave_) {
                                last_completed_autosave_sequence_ =
                                    autosave_sequence;
                            }
                        } else {
                            fail_project_request_locked(request_id, lfs::format_for_developer(writer_result.error()), writer_result.error());
                            if (chapters->standalone)
                                record_project_at_iteration_failure_locked(chapters->iteration, path,
                                                                           last_project_writer_error_);
                        }
                        // Under the lock that publishes the outcome, and before the flags say the
                        // writer is done: whoever sees this save finished, or starts the next
                        // one, finds this save's end already queued.
                        ControlBoundary::instance().notify(ControlHook::SaveEnd, save_end);
                        project_writer_in_flight_.store(
                            false,
                            std::memory_order_release);
                        project_writer_done_.store(
                            true,
                            std::memory_order_release);
                    }
                    if (!writer_result) {
                        LOG_ERROR(
                            "Background .licht append failed for {}: {}",
                            lfs::core::path_to_utf8(
                                path),
                            lfs::format_for_developer(
                                writer_result.error()));
                    }
                });
        } catch (const std::exception& error) {
            // The flags first: they must not stay "in flight" if building the end fails too.
            project_writer_in_flight_.store(
                false, std::memory_order_release);
            project_writer_done_.store(
                true, std::memory_order_release);
            ControlBoundary::instance().notify(
                ControlHook::SaveEnd,
                ended_save(save_ctx, false,
                           std::string("Failed to start .licht project writer: ") + error.what(),
                           0, path, std::chrono::steady_clock::now()));
            const std::lock_guard lock(
                project_snapshot_mutex_);
            writer_failed_before_publish_ = true;
            fail_project_request_locked(
                request_id, error.what());
            LOG_ERROR(
                "Failed to start .licht project writer: {}",
                error.what());
        }
    }

    void Trainer::observe_training_step_duration(
        const int iteration,
        const double elapsed_ms,
        const bool topology_changed) {
        if (!(elapsed_ms >= 0.0) ||
            !std::isfinite(elapsed_ms)) {
            return;
        }
        std::lock_guard lock(
            project_snapshot_mutex_);
        project_step_regression_.observe(
            iteration, elapsed_ms,
            topology_changed);
    }

    void Trainer::handle_control_requests(int iter, std::stop_token stop_token) {
        apply_pending_params_at_safe_point();

        // Check stop token first
        if (stop_token.stop_requested()) {
            stop_requested_ = true;
            return;
        }

        // Handle pause/resume
        if (pause_requested_.load() && !is_paused_.load()) {
            publish_settled_model();
            is_paused_ = true;
            if (progress_) {
                progress_->pause();
            }
            if (on_paused_) {
                on_paused_(get_progress_iteration());
            }
            // B3: the previous step is complete; release the production loss arena.
            if (training_ops_ != nullptr && training_ops_->photometric != nullptr)
                training_ops_->photometric->reset(photo_saved_);
            if (roi_report_photo_.backend)
                training_ops_->photometric->reset(roi_report_photo_);
            if (training_ops_ != nullptr && training_ops_->fast != nullptr)
                training_ops_->fast->release_caches(fast_saved_);
            training_session_ops().resize_arena("B3 pause", true);
            if (training_ops_ != nullptr && training_ops_->gsplat != nullptr)
                training_ops_->gsplat->release_caches(gsplat_saved_);
            LOG_INFO("Training paused at iteration {}", get_progress_iteration());
            lfs::diagnostics::VramProfiler::instance().mark("training_pause");
            LOG_DEBUG("Click 'Resume Training' to continue.");
        } else if (!pause_requested_.load() && is_paused_.load()) {
            is_paused_ = false;
            if (progress_) {
                progress_->resume(
                    iter,
                    current_loss_.load(),
                    static_cast<int>(reported_gaussian_count(strategy_->get_model())),
                    get_progress_phase(iter));
            }
            LOG_INFO("Training resumed at iteration {}", iter);
            lfs::diagnostics::VramProfiler::instance().mark("training_resume");
        }

        // Handle stop request - this permanently stops training
        if (stop_requested_.load()) {
            // B3: no new forward work will consume these views.
            if (training_ops_ != nullptr && training_ops_->photometric != nullptr)
                training_ops_->photometric->reset(photo_saved_);
            if (roi_report_photo_.backend)
                training_ops_->photometric->reset(roi_report_photo_);
            LOG_INFO("Stopping training permanently at iteration {}...", iter);
            lfs::diagnostics::VramProfiler::instance().mark("training_stop");
        }
    }

    bool Trainer::service_evaluation_controls(int iteration, std::stop_token stop_token) {
        if (!pause_requested_.load(std::memory_order_acquire) &&
            !stop_requested_.load(std::memory_order_acquire) &&
            !stop_token.stop_requested()) {
            return true;
        }

        handle_control_requests(iteration, stop_token);
        while (is_paused_.load(std::memory_order_acquire) &&
               !stop_requested_.load(std::memory_order_acquire) &&
               !stop_token.stop_requested()) {
            consume_requested_project_snapshot(project_snapshot_iteration());
            // Paused, the step's end, where its save hooks run, is not reached.
            run_save_hooks();
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            handle_control_requests(iteration, stop_token);
        }
        return !stop_requested_.load(std::memory_order_acquire) &&
               !stop_token.stop_requested();
    }

    inline float inv_weight_piecewise(int step, int max_steps) {
        // Phases by fraction of training
        const float phase = std::max(0.f, std::min(1.f, step / float(std::max(1, max_steps))));

        const float limit_hi = 1.0f / 4.0f;  // start limit
        const float limit_mid = 2.0f / 4.0f; // middle limit
        const float limit_lo = 3.0f / 4.0f;  // final limit

        const float weight_hi = 1.0f;  // start weight
        const float weight_mid = 0.5f; // middle weight
        const float weight_lo = 0.0f;  // final weight

        if (phase < limit_hi) {
            return weight_hi; // hold until bypasses the start limit
        } else if (phase < limit_mid) {
            const float t = (phase - limit_hi) / (limit_mid - limit_hi);
            return weight_hi + (weight_mid - weight_hi) * t; // decay to mid value
        } else {
            const float t = (phase - limit_mid) / (limit_lo - limit_mid);
            return weight_mid + (weight_lo - weight_mid) * t; // decay to final value
        }
    }

    namespace {
        constexpr float TWO_PI = static_cast<float>(M_PI * 2.0);
        constexpr float PHASE_OFFSET_G = TWO_PI / 3.0f;
        constexpr float PHASE_OFFSET_B = TWO_PI * 2.0f / 3.0f;
        constexpr float CLAMP_EPS = 1e-4f;
        constexpr int BG_PERIOD_R = 37;
        constexpr int BG_PERIOD_G = 41;
        constexpr int BG_PERIOD_B = 43;
    } // anonymous namespace

    lfs::core::Tensor& Trainer::background_for_step(int iter) {
        if (skybox_active() || !params_.optimization.bg_modulation) {
            return background_;
        }

        const float w = inv_weight_piecewise(iter, get_total_iterations());
        if (w <= 0.0f) {
            return background_;
        }

        // Sine-based RGB with prime periods for color diversity
        const float pr = TWO_PI * static_cast<float>(iter % BG_PERIOD_R) / BG_PERIOD_R;
        const float pg = TWO_PI * static_cast<float>(iter % BG_PERIOD_G) / BG_PERIOD_G;
        const float pb = TWO_PI * static_cast<float>(iter % BG_PERIOD_B) / BG_PERIOD_B;

        const float result[3] = {
            std::clamp(0.5f * (1.0f + std::sin(pr)) * w, CLAMP_EPS, 1.0f - CLAMP_EPS),
            std::clamp(0.5f * (1.0f + std::sin(pg + PHASE_OFFSET_G)) * w, CLAMP_EPS, 1.0f - CLAMP_EPS),
            std::clamp(0.5f * (1.0f + std::sin(pb + PHASE_OFFSET_B)) * w, CLAMP_EPS, 1.0f - CLAMP_EPS)};

        if (bg_mix_buffer_.is_empty()) {
            bg_mix_buffer_ = lfs::core::Tensor::empty(
                {3}, lfs::core::Device::GPU, lfs::core::DataType::Float32);
            bg_mix_buffer_.set_stream(*training_queue_);
        }

        // This buffer and its consumers share the training queue, so each upload
        // follows the previous iteration's consumers in stream order. Only the
        // staging slot being reused can wait; the host never waits for this upload.
        const size_t slot = static_cast<size_t>(iter) % BG_MIX_STAGING_SLOT_COUNT;
        auto& upload = bg_mix_uploads_[slot];
        if (upload.pending() && !upload.poll())
            upload.wait();
        upload.enqueue(bg_mix_buffer_, std::as_bytes(std::span(result)),
                       *training_queue_);
        return bg_mix_buffer_;
    }

    void Trainer::clearBackgroundImageCache() {
        bg_image_cache_.clear();
        bg_image_cache_bytes_ = 0;
        bg_image_cache_clock_ = 0;
    }

    void Trainer::clear_thin_structure_cache() {
        thin_structure_map_key_.reset();
        structure_denominators_.clear();
        report_structure_denominators_.clear();
        thin_structure_workspace_ = {};
        thin_structure_map_buffer_ = {};
        thin_structure_weight_buffer_ = {};
    }

    core::Tensor Trainer::get_thin_structure_map(const int camera_uid, const core::Tensor& image, const float weight,
                                                 const core::Tensor& photometric_mask) {
        if (weight == 0.0f)
            return {};
        using namespace lfs::core;
        LFS_ASSERT(image.ndim() == 3 && image.shape()[0] == 3);
        const size_t height = image.shape()[1], width = image.shape()[2];
        const bool masked = photometric_mask.is_valid() && photometric_mask.numel() > 0;
        const auto mask_mode = masked && params_.optimization.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore
                                   ? kernels::MaskPhotoMode::SegmentAndIgnore
                                   : kernels::MaskPhotoMode::BinaryGt0;
        const ThinStructureMapKey key{camera_uid, height, width, edge_weight_preprocessing_generation_,
                                      masked ? photometric_mask.data_ptr() : nullptr, mask_mode,
                                      masked ? params_.optimization.mask_threshold : 0.0f,
                                      masked && training_inverts_masks(
                                                    params_.optimization.mask_mode,
                                                    params_.optimization.invert_masks)};
        if (thin_structure_map_key_ == key) {
            thin_structure_map_buffer_.sync_to_stream(image.execution_target());
            return thin_structure_map_buffer_;
        }
        if (!thin_structure_map_buffer_.is_valid() || thin_structure_map_buffer_.shape() != TensorShape{height, width})
            thin_structure_map_buffer_ = Tensor::empty({height, width}, Device::GPU);
        if (masked)
            kernels::ridge_structure_map(image, thin_structure_map_buffer_, thin_structure_workspace_,
                                         photometric_mask, mask_mode);
        else
            kernels::ridge_structure_map(image, thin_structure_map_buffer_, thin_structure_workspace_);
        thin_structure_map_key_ = key;
        return thin_structure_map_buffer_;
    }

    void Trainer::clearEdgeWeightCache() {
        ++edge_weight_preprocessing_generation_;
        edge_weight_scoring_active_ = false;
        edge_map_buffer_ = {};
    }

    lfs::core::Tensor Trainer::get_edge_weight_map(
        const lfs::core::Tensor& gt_image,
        const lfs::core::Tensor& photometric_mask) {
        LFS_ASSERT_MSG(gt_image.is_valid() && gt_image.device() == lfs::core::Device::GPU &&
                           gt_image.ndim() == 3 && gt_image.shape()[0] >= 3,
                       "edge-weight input must be CHW image data on the GPU");
        LFS_ASSERT_MSG(gt_image.dtype() == lfs::core::DataType::Float32 ||
                           gt_image.dtype() == lfs::core::DataType::UInt8,
                       "edge-weight input must be float32 or uint8");

        const size_t height = gt_image.shape()[1];
        const size_t width = gt_image.shape()[2];
        LFS_ASSERT_MSG(width == 0 || height <= std::numeric_limits<size_t>::max() / width / sizeof(float),
                       "edge-weight map byte size overflow");
        const lfs::core::TensorShape map_shape{height, width};
        const auto stream = lfs::core::TensorExecutionTarget::current();
        gt_image.sync_to_stream(stream);

        if (!edge_map_buffer_.is_valid() || edge_map_buffer_.shape() != map_shape ||
            edge_map_buffer_.dtype() != lfs::core::DataType::Float32) {
            edge_map_buffer_ = lfs::core::Tensor::empty_exact(map_shape, lfs::core::DataType::Float32);
        }
        edge_map_buffer_.set_stream(stream);
        // Per-view splat edge scores are immediately divided by their positive median
        // in on_edge_score_accumulated[_sparse]; since blend accumulation and warp
        // sampling are strictly linear in edge_weight_map, pixel-level median scaling
        // cancels out identically, saving a full-image radix-select pass every step.
        losses::compute_edge_weight_map(
            gt_image, photometric_mask,
            params_.optimization.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore,
            edge_map_buffer_, /*normalize_median=*/false);
        return edge_map_buffer_;
    }

    lfs::core::Tensor Trainer::get_background_image_for_camera(int width, int height) {
        // Return empty tensor if no background image is loaded
        if (!bg_image_base_.is_valid() || bg_image_base_.is_empty()) {
            return lfs::core::Tensor();
        }

        // Check cache first - key is (height << 32) | width
        const uint64_t cache_key = (static_cast<uint64_t>(height) << 32) | static_cast<uint64_t>(width);
        auto it = bg_image_cache_.find(cache_key);
        if (it != bg_image_cache_.end()) {
            it->second.last_used = ++bg_image_cache_clock_;
            return it->second.tensor;
        }

        // Resize background image to match camera dimensions
        const int src_h = static_cast<int>(bg_image_base_.shape()[1]);
        const int src_w = static_cast<int>(bg_image_base_.shape()[2]);
        const int channels = static_cast<int>(bg_image_base_.shape()[0]);

        // If dimensions match, use the original
        if (src_w == width && src_h == height) {
            return bg_image_base_;
        }

        // Create resized tensor
        auto resized = lfs::core::Tensor::empty(
            {static_cast<size_t>(channels), static_cast<size_t>(height), static_cast<size_t>(width)},
            lfs::core::Device::GPU,
            lfs::core::DataType::Float32);

        bg_image_base_.sync_to_stream(lfs::core::TensorExecutionTarget::current());
        // Use bilinear resize kernel
        training_ops_->training_image->resize_background(bg_image_base_, resized);

        // Cache only if this physical bucket can fit under the hard byte ceiling.
        // Returned Tensor copies retain storage safely if an older entry is evicted.
        const auto allocation_bytes = training_session_ops().allocation_bytes(resized.bytes());
        if (allocation_bytes <= BG_IMAGE_CACHE_BUDGET_BYTES) {
            while (!bg_image_cache_.empty() &&
                   bg_image_cache_bytes_ > BG_IMAGE_CACHE_BUDGET_BYTES - allocation_bytes) {
                const auto lru = std::min_element(
                    bg_image_cache_.begin(), bg_image_cache_.end(), [](const auto& left, const auto& right) {
                        return left.second.last_used < right.second.last_used;
                    });
                bg_image_cache_bytes_ -= std::min(bg_image_cache_bytes_, lru->second.allocation_bytes);
                bg_image_cache_.erase(lru);
            }

            bg_image_cache_.emplace(
                cache_key,
                BackgroundImageCacheEntry{
                    .tensor = resized,
                    .allocation_bytes = allocation_bytes,
                    .last_used = ++bg_image_cache_clock_});
            bg_image_cache_bytes_ += allocation_bytes;
            LFS_ASSERT_MSG(
                bg_image_cache_bytes_ <= BG_IMAGE_CACHE_BUDGET_BYTES,
                "Background image cache exceeded its physical byte budget");
        }
        LOG_DEBUG("Background image resized: {}x{} -> {}x{}", src_w, src_h, width, height);

        return resized;
    }

    lfs::core::Tensor Trainer::get_random_background_for_camera(int width, int height, int iteration) {
        const lfs::core::TensorShape shape{3, static_cast<size_t>(height), static_cast<size_t>(width)};

        if (!random_bg_buffer_.is_valid() || random_bg_buffer_.shape() != shape) {
            random_bg_buffer_ = lfs::core::Tensor::empty(shape, lfs::core::Device::GPU, lfs::core::DataType::Float32);
        }

        // Bound at initialize(); before that, the selected backend's table (training stays on one backend).
        const auto* const ops = training_ops_ != nullptr ? training_ops_ : &training_ops(core::default_gpu_backend());
        if (ops->training_image == nullptr)
            throw std::runtime_error(unavailable_training_family(core::default_gpu_backend(), Family::TrainingImage)
                                         .value_or("Training image ops are unavailable"));
        random_bg_buffer_.set_stream(lfs::core::TensorExecutionTarget::current());
        ops->training_image->random_background(random_bg_buffer_, static_cast<uint64_t>(iteration));

        return random_bg_buffer_;
    }

    BackgroundSH& Trainer::ensure_skybox() {
        if (!skybox_) {
            skybox_ = std::make_unique<BackgroundSH>();
            skybox_->set_gut_lens_domain(params_.optimization.gut);
        }
        return *skybox_;
    }

    std::shared_ptr<const lfs::core::SkyboxSHSnapshot> Trainer::skybox_snapshot() const {
        std::lock_guard lock(skybox_snapshot_mutex_);
        return skybox_snapshot_;
    }

    void Trainer::publish_skybox_snapshot(
        const std::optional<lfs::core::SkyboxShellBounds>& shell_bounds) {
        if (!skybox_ || !skybox_->values().is_valid()) {
            clear_skybox_snapshot();
            return;
        }
        const int degree = std::clamp(skybox_->degree(), 0, BackgroundSH::kMaxDegree);
        const size_t count = static_cast<size_t>(3 * skybox_->num_coeffs());
        const auto host_coeffs = skybox_->values().slice(0, 0, 1).cpu().contiguous();
        const float* src = host_coeffs.ptr<float>();
        auto snapshot = std::make_shared<lfs::core::SkyboxSHSnapshot>();
        snapshot->degree = degree;
        std::copy_n(src, std::min(count, snapshot->coeffs.size()), snapshot->coeffs.begin());
        snapshot->up_axis = skybox_->up_axis();
        skybox_->bake_residual_to_snapshot(*snapshot);
        if (shell_bounds && shell_bounds->valid()) {
            snapshot->shell_center = shell_bounds->center;
            snapshot->shell_radius = shell_bounds->radius;
        }
        std::lock_guard lock(skybox_snapshot_mutex_);
        if (!(shell_bounds && shell_bounds->valid()) &&
            skybox_snapshot_ && skybox_snapshot_->shell_radius > 0.0f) {
            snapshot->shell_center = skybox_snapshot_->shell_center;
            snapshot->shell_radius = skybox_snapshot_->shell_radius;
        }
        snapshot->revision = ++skybox_snapshot_revision_;
        skybox_snapshot_ = std::move(snapshot);
    }

    void Trainer::clear_skybox_snapshot() {
        std::lock_guard lock(skybox_snapshot_mutex_);
        skybox_snapshot_.reset();
    }

    // SfM support comes from the original reconstruction only: never from LiDAR, random or explicitly supplied
    // initial content, nor when EVERY training view already has segmentation masks deciding the sky.
    // Mixed datasets (some masked, some unmasked) keep SfM sky priors for the unmasked views.
    bool Trainer::eligible_for_sfm_support() const {
        return strategy_ && train_dataset_ && !params_.optimization.use_lidar_priors &&
               !params_.optimization.random && !params_.init_path && !all_skybox_segment_masks();
    }

    // Fresh starts and resumes reject seeds under the same conditions, so both rebuild the same support.
    bool Trainer::eligible_for_sfm_seed_rejection() const {
        return eligible_for_sfm_support() && !strategy_->get_model().has_frozen_ranges();
    }

    Trainer::SkyboxMaskCoverageCache Trainer::resolve_skybox_mask_coverage() const {
        using lfs::core::param::MaskMode;
        const auto& opt = params_.optimization;
        const void* dataset_ptr = train_dataset_.get();
        const size_t cam_count = train_dataset_ ? train_dataset_->get_cameras().size() : 0u;
        const std::uint64_t mask_rev = lfs::core::Camera::global_mask_revision();
        if (skybox_mask_coverage_cache_ &&
            skybox_mask_coverage_cache_->dataset == dataset_ptr &&
            skybox_mask_coverage_cache_->camera_count == cam_count &&
            skybox_mask_coverage_cache_->mask_mode == opt.mask_mode &&
            skybox_mask_coverage_cache_->use_alpha_as_mask == opt.use_alpha_as_mask &&
            skybox_mask_coverage_cache_->mask_revision == mask_rev) {
            return *skybox_mask_coverage_cache_;
        }
        SkyboxMaskCoverageCache result{
            .dataset = dataset_ptr,
            .camera_count = cam_count,
            .mask_mode = opt.mask_mode,
            .use_alpha_as_mask = opt.use_alpha_as_mask,
            .mask_revision = mask_rev,
            .any_masked = false,
            .all_masked = false,
        };
        if ((opt.mask_mode == MaskMode::Segment || opt.mask_mode == MaskMode::SegmentAndIgnore) &&
            train_dataset_) {
            bool saw_camera = false;
            bool all = true;
            for (const auto& cam : train_dataset_->get_cameras()) {
                if (!cam)
                    continue;
                saw_camera = true;
                const bool masked = cam->has_mask() || (opt.use_alpha_as_mask && cam->has_alpha());
                if (masked)
                    result.any_masked = true;
                else
                    all = false;
            }
            result.all_masked = saw_camera && all;
        }
        skybox_mask_coverage_cache_ = result;
        return result;
    }

    bool Trainer::any_skybox_segment_masks() const {
        return resolve_skybox_mask_coverage().any_masked;
    }

    bool Trainer::all_skybox_segment_masks() const {
        return resolve_skybox_mask_coverage().all_masked;
    }

    lfs::core::SkyboxShellOptions Trainer::export_shell_options() const {
        auto opts = params_.optimization.use_lidar_priors ? lfs::core::make_lidar_skybox_shell_options()
                                                          : lfs::core::SkyboxShellOptions{};
        opts.center = sky_capture_center_;
        opts.auto_center = false;
        opts.camera_extent = sky_camera_extent_;
        // The sphere the foreground was fitted into stays the shell of every later export.
        if (const auto snap = skybox_snapshot(); snap && snap->shell_radius > 0.0f) {
            opts.center = snap->shell_center;
            opts.radius = snap->shell_radius;
        }
        return opts;
    }

    void Trainer::compute_sky_capture_volume() {
        sky_camera_extent_ = 0.0f;
        sky_capture_center_ = {0.0f, 0.0f, 0.0f};
        sky_capture_radius_ = 0.0f;
        const float scene_scale = strategy_ ? strategy_->get_model().get_scene_scale() : 0.0f;
        const float valid_scale = (std::isfinite(scene_scale) && scene_scale > 0.0f) ? scene_scale : 0.0f;
        if (!train_dataset_) {
            sky_capture_radius_ = valid_scale;
            return;
        }
        std::vector<std::array<float, 3>> positions;
        const auto& cameras = train_dataset_->get_cameras();
        positions.reserve(cameras.size());
        double cx = 0.0, cy = 0.0, cz = 0.0;
        for (const auto& cam : cameras) {
            if (!cam)
                continue;
            const auto pos = cam->cam_position();
            if (!pos.is_valid() || pos.numel() < 3)
                continue;
            const auto pos_cpu = pos.cpu().to(lfs::core::DataType::Float32).contiguous();
            const float* p = pos_cpu.ptr<float>();
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
                continue;
            positions.push_back({p[0], p[1], p[2]});
            cx += p[0];
            cy += p[1];
            cz += p[2];
        }
        if (positions.empty()) {
            sky_capture_radius_ = valid_scale;
            return;
        }
        const double inv_n = 1.0 / static_cast<double>(positions.size());
        cx *= inv_n;
        cy *= inv_n;
        cz *= inv_n;
        sky_capture_center_ = {static_cast<float>(cx), static_cast<float>(cy), static_cast<float>(cz)};
        std::vector<float> dists;
        dists.reserve(positions.size());
        for (const auto& p : positions) {
            const double dx = p[0] - cx;
            const double dy = p[1] - cy;
            const double dz = p[2] - cz;
            dists.push_back(static_cast<float>(std::sqrt(dx * dx + dy * dy + dz * dz)));
        }
        sky_camera_extent_ = *std::max_element(dists.begin(), dists.end());
        const size_t p90_idx = std::min(dists.size() - 1,
                                        static_cast<size_t>(0.90 * static_cast<double>(dists.size() - 1)));
        std::nth_element(dists.begin(), dists.begin() + p90_idx, dists.end());
        sky_capture_radius_ = std::max(dists[p90_idx], valid_scale);
    }

    void Trainer::resolve_skybox_state_after_load(const bool saved_enclosed, const bool had_skybox_block) {
        params_.optimization.bg_modulation =
            (params_.optimization.bg_mode == lfs::core::param::BackgroundMode::Modulation);
        compute_sky_capture_volume();
        lidar_scene_enclosed_ = params_.optimization.use_lidar_priors && saved_enclosed;
        if (params_.optimization.bg_mode != lfs::core::param::BackgroundMode::Skysphere) {
            lidar_enclosed_random_bg_.store(false, std::memory_order_release);
            skybox_state_.store(SkyboxState::Off, std::memory_order_release);
            skybox_notice_.store(SkyboxNotice::None, std::memory_order_release);
            skybox_disable_nullspace_reg_ = false;
            skybox_bg_buffer_ = {};
            eval_skybox_bg_buffer_ = {};
            clear_skybox_snapshot();
            if (skybox_ && skybox_->step_count() == 0 && !skybox_->is_closed_black()) {
                skybox_.reset();
            }
            return;
        }
        if (lidar_scene_enclosed_ && !any_skybox_segment_masks()) {
            if (train_dataset_) {
                auto& sky = ensure_skybox();
                (void)sky.fit_parallax_prior(train_dataset_->get_cameras(), /*retain_mv_thumbs=*/false,
                                             sky_source_masks(params_.optimization));
                cached_lidar_up_axis_ = sky.up_axis();
            }
            const std::unique_lock<std::shared_mutex> render_lock(render_mutex_);
            lidar_enclosed_random_bg_.store(true, std::memory_order_release);
            skybox_state_.store(SkyboxState::Off, std::memory_order_release);
            skybox_notice_.store(SkyboxNotice::None, std::memory_order_release);
            skybox_disable_nullspace_reg_ = false;
            skybox_bg_buffer_ = {};
            eval_skybox_bg_buffer_ = {};
            clear_skybox_snapshot();
            skybox_.reset();
            return;
        }
        lidar_enclosed_random_bg_.store(false, std::memory_order_release);
        auto& sky = ensure_skybox();
        if (params_.optimization.use_lidar_priors && !had_skybox_block && train_dataset_) {
            const auto summary = sky.fit_parallax_prior(
                train_dataset_->get_cameras(), /*retain_mv_thumbs=*/false, sky_source_masks(params_.optimization));
            skybox_disable_nullspace_reg_ = summary.narrow_sky;
        }
        if (sky.is_closed_black() && !any_skybox_segment_masks()) {
            sky.initialize_neutral_learnable();
            skybox_disable_nullspace_reg_ = true;
            skybox_notice_.store(SkyboxNotice::WeakDetectionNeutral, std::memory_order_release);
            LOG_WARN("Resumed skysphere had weak sky detection; enabling neutral learnable skysphere with foreground protection");
        } else {
            skybox_notice_.store(SkyboxNotice::None, std::memory_order_release);
        }
        if (params_.optimization.use_lidar_priors && !had_skybox_block && !sky.is_closed_black()) {
            sky.enable_residual_map(/*use_prior_gate=*/false, /*width=*/1024, /*height=*/256,
                                    /*warmup_start_step=*/400, /*warmup_ramp_steps=*/600);
        }
        skybox_state_.store(SkyboxState::Active, std::memory_order_release);
        publish_skybox_snapshot();
    }

    void Trainer::evaluate_lidar_enclosure_switch() {
        if (!lidar_priors_active_ || !lidar_priors_ || !train_dataset_ ||
            params_.optimization.bg_mode != lfs::core::param::BackgroundMode::Skysphere ||
            any_skybox_segment_masks()) {
            return;
        }
        // Preserve a resumed checkpoint whose skysphere has already been trained.
        if (skybox_ && skybox_->step_count() > 0) {
            return;
        }
        const bool use_ignore_masks =
            params_.optimization.mask_mode == lfs::core::param::MaskMode::Ignore ||
            params_.optimization.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore;
        std::array<float, 3> up_hint{};
        const std::array<float, 3>* up_ptr = nullptr;
        if (skybox_) {
            up_hint = skybox_->up_axis();
            up_ptr = &up_hint;
        } else if (cached_lidar_up_axis_) {
            up_hint = *cached_lidar_up_axis_;
            up_ptr = &up_hint;
        }
        const auto enc = lidar_priors_->ops().no_return_fraction(
            lidar_priors_->state(), train_dataset_->get_cameras(),
            {.apply_ignore_masks = use_ignore_masks,
             .resize_factor = params_.dataset.resize_factor,
             .max_width = params_.dataset.max_width,
             .invert_masks = training_inverts_masks(params_.optimization.mask_mode, params_.optimization.invert_masks),
             .mask_threshold = params_.optimization.mask_threshold,
             .max_views = 48,
             .max_dim = 480,
             .up = up_ptr});
        constexpr size_t kMinEnclosurePoints = 10000;
        constexpr size_t kMinEnclosureViews = 4;
        constexpr size_t kMinEnclosureValidPixels = 100000;
        constexpr float kMaxEnclosedNoReturnFraction = 0.005f;
        constexpr float kMaxEnclosedSingleViewNoReturn = 0.02f;
        const bool enclosed =
            lidar_priors_->info().points >= kMinEnclosurePoints &&
            enc.views >= kMinEnclosureViews &&
            enc.valid_pixels >= kMinEnclosureValidPixels &&
            enc.fraction < kMaxEnclosedNoReturnFraction &&
            enc.max_view_fraction < kMaxEnclosedSingleViewNoReturn;
        if (enclosed && (user_edited_bg_ || params_.overrides.has_optimization_key("bg_mode"))) {
            LOG_WARN("LiDAR enclosure check: no_return={:.4f} max_view={:.4f} ({} views, {} valid px) -> "
                     "ENCLOSED; overriding requested --bg-mode skysphere with random background to prevent wall holes",
                     enc.fraction, enc.max_view_fraction,
                     enc.views, enc.valid_pixels);
        } else {
            LOG_INFO("LiDAR enclosure check: no_return={:.4f} max_view={:.4f} ({} views, {} valid px) -> {}",
                     enc.fraction, enc.max_view_fraction,
                     enc.views, enc.valid_pixels,
                     enclosed ? "ENCLOSED (disabling skysphere, using random background)" : "OPEN (keeping skysphere)");
        }
        if (!enclosed) {
            const bool was_restored_enclosed = lidar_scene_enclosed_ ||
                                               lidar_enclosed_random_bg_.load(std::memory_order_acquire);
            lidar_scene_enclosed_ = false;
            lidar_enclosed_random_bg_.store(false, std::memory_order_release);
            if (was_restored_enclosed && !skybox_) {
                auto new_sky = std::make_unique<BackgroundSH>();
                new_sky->set_gut_lens_domain(params_.optimization.gut);
                const auto summary = new_sky->fit_parallax_prior(
                    train_dataset_->get_cameras(), /*retain_mv_thumbs=*/false, sky_source_masks(params_.optimization));
                bool disable_nullspace_reg = summary.narrow_sky;
                SkyboxNotice notice = SkyboxNotice::None;
                if (new_sky->is_closed_black() && !any_skybox_segment_masks()) {
                    new_sky->initialize_neutral_learnable();
                    disable_nullspace_reg = true;
                    notice = SkyboxNotice::WeakDetectionNeutral;
                }
                if (!new_sky->is_closed_black()) {
                    new_sky->enable_residual_map(/*use_prior_gate=*/false, /*width=*/1024, /*height=*/256,
                                                 /*warmup_start_step=*/400, /*warmup_ramp_steps=*/600);
                }
                {
                    const std::unique_lock<std::shared_mutex> render_lock(render_mutex_);
                    skybox_ = std::move(new_sky);
                    skybox_disable_nullspace_reg_ = disable_nullspace_reg;
                    skybox_notice_.store(notice, std::memory_order_release);
                    skybox_state_.store(SkyboxState::Active, std::memory_order_release);
                    publish_skybox_snapshot();
                }
                LOG_INFO("LiDAR enclosure check re-evaluated restored checkpoint as OPEN; enabling skysphere");
            }
            return;
        }
        const std::unique_lock<std::shared_mutex> render_lock(render_mutex_);
        if (skybox_) {
            cached_lidar_up_axis_ = skybox_->up_axis();
        }
        lidar_scene_enclosed_ = true;
        lidar_enclosed_random_bg_.store(true, std::memory_order_release);
        skybox_state_.store(SkyboxState::Off, std::memory_order_release);
        skybox_notice_.store(SkyboxNotice::None, std::memory_order_release);
        solid_bg_hole_sealing_enabled_.store(false, std::memory_order_release);
        skybox_disable_nullspace_reg_ = false;
        skybox_bg_buffer_ = {};
        eval_skybox_bg_buffer_ = {};
        clear_skybox_snapshot();
        skybox_.reset();
    }

    void Trainer::evaluate_solid_bg_hole_sealing() {
        solid_bg_hole_sealing_enabled_.store(false, std::memory_order_release);
        if (!train_dataset_ || lidar_priors_active_ || params_.optimization.use_lidar_priors) {
            return;
        }
        const auto& opt = params_.optimization;
        if (effective_bg_mode(opt) != lfs::core::param::BackgroundMode::SolidColor ||
            opt.mask_mode != lfs::core::param::MaskMode::None ||
            composite_target_alpha_ ||
            (scene_ && scene_->imagesHaveAlpha()) ||
            user_edited_bg_ ||
            params_.cli_bg_color_set ||
            opt.bg_color != lfs::core::param::OptimizationParameters{}.bg_color ||
            params_.overrides.has_optimization_key("bg_mode") ||
            params_.overrides.has_optimization_key("bg_color")) {
            return;
        }
        const auto& cams = train_dataset_->get_cameras();
        if (cams.empty()) {
            return;
        }
        for (const auto& cam : cams) {
            if (cam && (cam->has_mask() || cam->has_alpha())) {
                return;
            }
        }

        // Per-edge and pooled smoothstep border-response gate aligned with the sealing kernel's
        // [0.08, 0.14] color window: disables sealing on RGB-only studio/turntable backdrops
        // (including dark-gray backdrops), unmasked circular fisheye corners, or sky edges.
        constexpr size_t kMaxSamples = 16;
        constexpr int kPreviewWidth = 96;
        constexpr float kMaxBorderResponse = 0.25f;
        constexpr float kMaxP90ViewEdge = 0.65f;
        constexpr double kPhiConj = 0.6180339887498948482;
        const size_t n_cams = cams.size();
        std::vector<size_t> selected;
        selected.reserve(std::min(n_cams, kMaxSamples));
        if (n_cams <= kMaxSamples) {
            for (size_t i = 0; i < n_cams; ++i)
                selected.push_back(i);
        } else {
            std::vector<uint8_t> used(n_cams, 0u);
            double frac = 0.5;
            for (size_t k = 0; k < n_cams * 2 && selected.size() < kMaxSamples; ++k) {
                const size_t idx = std::min(n_cams - 1, static_cast<size_t>(frac * static_cast<double>(n_cams)));
                frac += kPhiConj;
                if (frac >= 1.0)
                    frac -= 1.0;
                if (!used[idx]) {
                    used[idx] = 1u;
                    selected.push_back(idx);
                }
            }
        }
        const float bg_r = opt.bg_color[0];
        const float bg_g = opt.bg_color[1];
        const float bg_b = opt.bg_color[2];

        std::vector<float> border_fracs;
        std::vector<float> view_max_edges;
        border_fracs.reserve(selected.size());
        view_max_edges.reserve(selected.size());
        double sum_top = 0.0, sum_bot = 0.0, sum_left = 0.0, sum_right = 0.0;
        for (const size_t idx : selected) {
            const auto& cam = cams[idx];
            if (!cam || !cam->has_image() || cam->image_path().empty() ||
                !lfs::core::native_fs::exists(cam->image_path())) {
                continue;
            }
            try {
                auto [raw_u8, w, h, ch] = lfs::core::load_image_dct_preview(cam->image_path(), kPreviewWidth);
                if (!raw_u8 || w < 6 || h < 6 || ch < 3) {
                    if (raw_u8)
                        lfs::core::free_image(raw_u8);
                    continue;
                }
                constexpr float kInv255 = 1.0f / 255.0f;
                size_t top_n = 0, bot_n = 0, left_n = 0, right_n = 0;
                double top_w = 0.0, bot_w = 0.0, left_w = 0.0, right_w = 0.0;
                const auto bg_seal_weight = [&](const int px, const int py) -> double {
                    const size_t off = (static_cast<size_t>(py) * static_cast<size_t>(w) + static_cast<size_t>(px)) *
                                       static_cast<size_t>(ch);
                    const float r = static_cast<float>(raw_u8[off + 0]) * kInv255;
                    const float g = static_cast<float>(raw_u8[off + 1]) * kInv255;
                    const float b = static_cast<float>(raw_u8[off + 2]) * kInv255;
                    const float d = std::max({std::fabs(r - bg_r), std::fabs(g - bg_g), std::fabs(b - bg_b)});
                    if (!(d < 0.14f))
                        return 0.0;
                    const float t = std::clamp((0.14f - d) / 0.06f, 0.0f, 1.0f);
                    return static_cast<double>(t * t * (3.0f - 2.0f * t));
                };
                for (int py = 0; py < 2; ++py) {
                    for (int px = 0; px < w; ++px) {
                        ++top_n;
                        top_w += bg_seal_weight(px, py);
                        ++bot_n;
                        bot_w += bg_seal_weight(px, h - 1 - py);
                    }
                }
                for (int py = 2; py < h - 2; ++py) {
                    for (int px = 0; px < 2; ++px) {
                        ++left_n;
                        left_w += bg_seal_weight(px, py);
                        ++right_n;
                        right_w += bg_seal_weight(w - 1 - px, py);
                    }
                }
                lfs::core::free_image(raw_u8);
                const size_t rim_total = top_n + bot_n + left_n + right_n;
                if (rim_total > 0 && top_n > 0 && bot_n > 0 && left_n > 0 && right_n > 0) {
                    const double rim_w = top_w + bot_w + left_w + right_w;
                    const double ft = top_w / static_cast<double>(top_n);
                    const double fb = bot_w / static_cast<double>(bot_n);
                    const double fl = left_w / static_cast<double>(left_n);
                    const double fr = right_w / static_cast<double>(right_n);
                    border_fracs.push_back(static_cast<float>(rim_w / static_cast<double>(rim_total)));
                    view_max_edges.push_back(static_cast<float>(std::max({ft, fb, fl, fr})));
                    sum_top += ft;
                    sum_bot += fb;
                    sum_left += fl;
                    sum_right += fr;
                }
            } catch (const std::exception& e) {
                LOG_WARN("SolidColor border check skipped unreadable preview image: {}", e.what());
            } catch (...) {
                LOG_WARN("SolidColor border check skipped unreadable preview image");
            }
        }
        if (border_fracs.empty()) {
            return;
        }
        const double inv_views = 1.0 / static_cast<double>(border_fracs.size());
        double sum = 0.0;
        for (float f : border_fracs)
            sum += static_cast<double>(f);
        const float mean_match = static_cast<float>(sum * inv_views);
        const float mean_top = static_cast<float>(sum_top * inv_views);
        const float mean_bot = static_cast<float>(sum_bot * inv_views);
        const float mean_left = static_cast<float>(sum_left * inv_views);
        const float mean_right = static_cast<float>(sum_right * inv_views);
        const float max_edge = std::max({mean_top, mean_bot, mean_left, mean_right});
        std::nth_element(border_fracs.begin(), border_fracs.begin() + border_fracs.size() / 2, border_fracs.end());
        const float med_match = border_fracs[border_fracs.size() / 2];
        const size_t p90_idx = std::min(
            view_max_edges.size() - 1,
            static_cast<size_t>(std::floor(0.90 * static_cast<double>(view_max_edges.size() - 1))));
        std::nth_element(view_max_edges.begin(), view_max_edges.begin() + static_cast<std::ptrdiff_t>(p90_idx),
                         view_max_edges.end());
        const float p90_view_edge = view_max_edges[p90_idx];
        const bool enable_sealing =
            (mean_match < kMaxBorderResponse &&
             med_match < kMaxBorderResponse &&
             max_edge < kMaxBorderResponse &&
             p90_view_edge < kMaxP90ViewEdge);
        solid_bg_hole_sealing_enabled_.store(enable_sealing, std::memory_order_release);
        LOG_INFO("SolidColor matched-pixel sealing {} (border_resp mean={:.3f}, median={:.3f}, max_edge={:.3f}, p90_edge={:.3f}, views={})",
                 enable_sealing ? "enabled" : "disabled",
                 mean_match, med_match, max_edge, p90_view_edge, border_fracs.size());
    }

    lfs::core::Tensor Trainer::training_mask(
        lfs::core::Camera& camera, const lfs::core::param::OptimizationParameters& opt) {
        auto mask = !composite_target_alpha_ && pipelined_mask_.is_valid() && pipelined_mask_.numel() > 0
                        ? pipelined_mask_
                        : camera.read_mask_prior(params_.dataset.resize_factor, params_.dataset.max_width,
                                                 training_inverts_masks(opt.mask_mode, opt.invert_masks),
                                                 opt.mask_threshold,
                                                 binarizes_mask(opt.mask_mode, opt.mask_threshold),
                                                 true,
                                                 mask_sampling_for(opt.mask_mode));
        if (mask.is_valid())
            mask.sync_to_stream(lfs::core::TensorExecutionTarget::current());
        return mask;
    }

    std::optional<BackgroundSHMask> Trainer::skybox_segment_mask(
        lfs::core::Camera& camera, const lfs::core::param::OptimizationParameters& opt) {
        using lfs::core::param::MaskMode;
        if (opt.mask_mode != MaskMode::Segment && opt.mask_mode != MaskMode::SegmentAndIgnore)
            return std::nullopt;
        if (!camera.has_mask() && !(opt.use_alpha_as_mask && camera.has_alpha()))
            return std::nullopt;
        auto mask = training_mask(camera, opt);
        if (!mask.is_valid() || mask.numel() == 0)
            return std::nullopt;
        return BackgroundSHMask{.mask = std::move(mask),
                                .segment_and_ignore = opt.mask_mode == MaskMode::SegmentAndIgnore};
    }

    lfs::core::Tensor Trainer::get_skybox_background_for_camera(const lfs::core::Camera& camera, const int iteration,
                                                                const BackgroundSHMask* mask) {
        auto& skybox = ensure_skybox();
        std::optional<std::array<float, 3>> solid;
        if (mask) {
            // Stratified pair-shuffled achromatic extreme contrast {(0,0,0), (1,1,1)}: delivers the exact
            // same E[|b - c|] = 0.50 and E[(b - c)^2] >= 0.25 sealing gradient for EVERY RGB color (white fog,
            // mid-gray cobblestones, dark shadows) with zero chromatic (R-G/G-B) variance so distant hazy
            // mountains and shaded stone walls never absorb purple/cyan/green color fringes.
            const uint32_t safe_iter = static_cast<uint32_t>(std::max(iteration, 0));
            const uint32_t pair_hash = ((safe_iter >> 1u) * 747796405u + 2891336453u);
            const uint32_t flip = (pair_hash >> 24u) & 1u;
            const float bw = ((safe_iter & 1u) ^ flip) ? 1.0f : 0.0f;
            solid = std::array{bw, bw, bw};
        }
        skybox.render(camera, skybox_bg_buffer_, mask, {}, solid);
        return skybox_bg_buffer_;
    }

    Trainer::RetryDecision Trainer::classify_forward_retry(
        const lfs::Error& forward_error,
        MutationStamp /*stamp*/,
        const unsigned attempts) noexcept {
        if (attempts >= 2) {
            return RetryDecision::DoNotRetry;
        }
        if (forward_error.code() != lfs::ErrorCode::ResourceExhausted) {
            return RetryDecision::DoNotRetry;
        }
        return RetryDecision::RetryForwardOnce;
    }

    Trainer::StepOomRecovery Trainer::classify_step_oom(
        const lfs::Error& step_error,
        const MutationStamp failed) noexcept {
        if (step_error.code() != lfs::ErrorCode::ResourceExhausted) {
            return StepOomRecovery::Fail;
        }
        if (failed.refine_undone) {
            return StepOomRecovery::SkipRest;
        }
        // Optimizer and refinement commits can stop halfway through the model.
        if (failed.phase == StepPhase::OptimizerCommit || failed.phase == StepPhase::RefinementCommit) {
            return StepOomRecovery::Fail;
        }
        // Repeating a step that already committed would repeat its commit.
        return failed.persistent_commit ? StepOomRecovery::SkipRest : StepOomRecovery::RetryIteration;
    }

    // Splits shrink their parents before the children land, so an undone
    // refine is not repeated; the step is dropped and the next refine grows.
    void Trainer::post_backward_or_undo(const int iter, RenderOutput& render_output, bool& refine_undone) {
        const RefineRowSnapshot rows_before(
            strategy_->get_model(), strategy_->get_optimizer(),
            [this](const std::function<void(lfs::core::Tensor&)>& visit) { strategy_->for_each_gaussian_row(visit); });
        try {
            strategy_->post_backward(iter, render_output);
        } catch (const lfs::core::MemoryAllocationError&) {
            refine_undone = rows_before.restore();
            throw;
        }
    }

    lfs::Status Trainer::recover_from_oom(const lfs::Error& cause) {
        training_session_ops().log_arena_failure("trainer.recover_from_oom");
        const auto synchronize = [this] {
            if (recovery_sync_for_testing_) {
                recovery_sync_for_testing_();
                return;
            }
            lfs::core::TensorCompletion completion;
            completion.include(lfs::core::default_gpu_backend());
            completion.wait();
        };
        const auto cuda_recovery_error = [&cause](const std::string_view operation,
                                                  const std::string_view detail) {
            return lfs::make_error(lfs::ErrorInit{
                                       .code = lfs::ErrorCode::Internal,
                                       .domain = lfs::ErrorDomain::CUDA,
                                       .user_message = "A CUDA error was detected while recovering from OOM.",
                                       .detail = std::format("{}: {}", operation, detail),
                                       .detection = LFS_SOURCE_SITE_CURRENT(),
                                   })
                .with_suppressed(cause);
        };

        try {
            synchronize();
        } catch (const std::exception& error) {
            return lfs::Status::failure(cuda_recovery_error(
                "device barrier during OOM recovery", error.what()));
        } catch (...) {
            return lfs::Status::failure(cuda_recovery_error(
                "device barrier during OOM recovery", "unknown failure"));
        }

        if (auto harvested = harvestLossReadbacks(true, false); !harvested) {
            auto typed = lfs::from_legacy_expected<void>(
                std::move(harvested),
                lfs::LegacyErrorContext{
                    .code = lfs::ErrorCode::Internal,
                    .domain = lfs::ErrorDomain::Training,
                    .operation = "harvest loss readbacks during OOM recovery",
                    .source = LFS_SOURCE_SITE_CURRENT(),
                });
            return lfs::Status::failure(
                std::move(typed).error().with_suppressed(cause));
        }

        training_session_ops().reset_arena();
        if (strategy_)
            strategy_->get_optimizer().phase_memory = {};
        if (auto loader = getActiveImageLoader())
            loader->reclaim_idle_decoded_frames();
        lfs::core::Tensor::trim_memory_pool();
        lfs::core::release_lazy_direct_storage_ahead();

        try {
            synchronize();
        } catch (const std::exception& error) {
            return lfs::Status::failure(cuda_recovery_error(
                "device barrier after OOM recovery reset", error.what()));
        } catch (...) {
            return lfs::Status::failure(cuda_recovery_error(
                "device barrier after OOM recovery reset", "unknown failure"));
        }
        // Densification planned for less than this view needed; stop it from
        // taking the room the retry relies on.
        if (strategy_)
            strategy_->get_optimizer().raise_vram_growth_reserve(kOomRecoveryReserveBytes);
        return {};
    }

    namespace {
        // Profiling hooks for perf_campaign/profile.sh via CLI `--profile-window=START:STOP`.
        // Session profiling at [START, STOP); NVTX per-iter ranges while the window
        // is active; the backend owns the diagnostic ranges.
        struct DiagnosticIterationGuard {
            bool active = false;
            ~DiagnosticIterationGuard() {
                if (active)
                    lfs::core::pop_gpu_range();
            }
        };

        // `source` averaged to height x width, or itself at that size already.
        [[nodiscard]] core::Tensor downsampled(const gpu_ops::TrainingImageOps& images, const core::Tensor& source,
                                               const int height, const int width, const gpu_ops::DownsampleKind kind) {
            auto dims = source.shape().dims();
            LFS_ASSERT_MSG(dims.size() >= 2 && height > 0 && width > 0, "Coarse images need [..., height, width]");
            const std::array size{static_cast<size_t>(height), static_cast<size_t>(width)};
            if (std::ranges::equal(std::span(dims).last(2), size))
                return source;
            std::ranges::copy(size, dims.end() - 2);
            auto destination = core::Tensor::empty(core::TensorShape(dims), core::Device::GPU, source.dtype());
            images.downsample(source, destination, kind);
            return destination;
        }

    } // namespace

    lfs::Result<Trainer::StepDisposition> Trainer::train_step(
        int iter,
        lfs::core::Camera* cam,
        lfs::core::Tensor gt_image,
        CameraBatch& batch,
        std::stop_token stop_token,
        const bool replay_fast_capacity) {
        const bool first_view = batch.completed == 0;
        const float view_weight = 1.f / static_cast<float>(batch.size);
        const FrameVramProbe vram_probe(iter);
        StepPhase current_phase = StepPhase::Forward;
        // A replay follows an attempt whose strategy hooks already changed the model.
        bool persistent_commit = replay_fast_capacity;
        bool refine_undone = false;
        const int prof_start = params_.optimization.profile_start_iter;
        const int prof_stop = params_.optimization.profile_stop_iter;
        const bool profile_window_active =
            prof_start >= 0 && prof_stop > prof_start && iter >= prof_start && iter < prof_stop;
        if (first_view && !replay_fast_capacity && iter == prof_start)
            training_ops_->session->profile(true);
        if (first_view && !replay_fast_capacity && iter == prof_stop)
            training_ops_->session->profile(false);
        DiagnosticIterationGuard diagnostic_iter_guard;
        if (profile_window_active) {
            char range_name[32];
            std::snprintf(range_name, sizeof(range_name), "train_step:%d", iter);
            lfs::core::push_gpu_range(range_name);
            diagnostic_iter_guard.active = true;
        }
        auto result = [&]() -> lfs::Result<StepDisposition> {
            try {
                LFS_VRAM_SCOPE("train.step");
                LOG_VRAM_DIFF("train.step");
                lfs::core::TensorLabelScope training_workspace_label("train.workspace");
                std::optional<GsplatTemporalSample> temporal_sample;
                if (temporal_range_) {
                    const auto timestamp = cam->capture_seconds();
                    if (!timestamp)
                        return lfs::make_error({
                            .code = lfs::ErrorCode::InvalidArgument,
                            .domain = lfs::ErrorDomain::Training,
                            .user_message = "Training observation has no capture timestamp",
                            .detection = LFS_SOURCE_SITE_CURRENT(),
                        });
                    // Obtain fresh tensor handles after each refinement can change the row layout.
                    temporal_sample.emplace(dynamic_cast<ITemporalTrainingStrategy&>(*strategy_).temporal_motion()->sample(*timestamp));
                    temporal_sample->batch_pose = &batch.temporal_pose;
                }
                if (first_view && !replay_fast_capacity && PerfBenchCollector::enabled()) {
                    PerfBenchCollector::instance().on_step_begin(iter);
                }
                if (!replay_fast_capacity)
                    PerfBenchCollector::phase_mark(PerfBenchCollector::PhaseBoundary::StepBegin, iter);
                if (live_vram_profiler_enabled()) {
                    auto& profiler = lfs::diagnostics::VramProfiler::instance();
                    profiler.beginIteration(iter);
                    training_session_ops().sample_memory();
                }

                if (params_.optimization.raster_backend() == lfs::core::param::RasterBackendId::ThreeDGUT) {
                    if (cam->camera_model_type() == core::CameraModelType::ORTHO) {
                        return lfs::make_error(lfs::ErrorInit{
                            .code = lfs::ErrorCode::InvalidArgument,
                            .domain = lfs::ErrorDomain::Training,
                            .user_message = "Training on cameras with ortho model is not supported yet.",
                            .detection = LFS_SOURCE_SITE_CURRENT(),
                        });
                    }
                } else if (!cam->is_undistort_prepared() &&
                           (params_.optimization.undistort || !training_ops_->fast->native_lens ||
                            !renders_through_calibrated_lens(*cam))) {
                    // A pinhole is distorted unless FastGS projects it as a plain pinhole, so all-zero coefficients
                    // train; calibrated native lenses bypass this check.
                    const auto plain_pinhole = [&] {
                        const auto lens = resolve_fastgs_lens(*cam);
                        return lens && lens->kind == core::ProjectionKind::Pinhole;
                    };
                    const bool distorted = cam->camera_model_type() == core::CameraModelType::PINHOLE
                                               ? !plain_pinhole()
                                               : cam->radial_distortion().numel() != 0 ||
                                                     cam->tangential_distortion().numel() != 0;
                    if (distorted) {
                        return lfs::make_error(lfs::ErrorInit{
                            .code = lfs::ErrorCode::InvalidArgument,
                            .domain = lfs::ErrorDomain::Training,
                            .user_message = params_.optimization.headless
                                                ? "Distorted images detected. Use --gut or --undistort to train on cameras with distortion."
                                                : "Distorted images detected. Enable GUT or Undistort in the Training panel to train on cameras with distortion.",
                            .detection = LFS_SOURCE_SITE_CURRENT(),
                            .fields = params_.optimization.headless
                                          ? lfs::SmallFields{}
                                          : lfs::SmallFields{}.add("message_key", std::string_view("messages.err_distorted_images")),
                        });
                    }
                    if (cam->camera_model_type() != core::CameraModelType::PINHOLE) {
                        return lfs::make_error(lfs::ErrorInit{
                            .code = lfs::ErrorCode::InvalidArgument,
                            .domain = lfs::ErrorDomain::Training,
                            .user_message = params_.optimization.headless
                                                ? "Use --gut or --undistort to train on cameras with non-pinhole model."
                                                : "Enable GUT or Undistort in the Training panel to train on cameras with a non-pinhole model.",
                            .detection = LFS_SOURCE_SITE_CURRENT(),
                            .fields = params_.optimization.headless
                                          ? lfs::SmallFields{}
                                          : lfs::SmallFields{}.add("message_key", std::string_view("messages.err_non_pinhole")),
                        });
                    }
                }

                if (first_view) {
                    current_iteration_ = iter;

                    // Check control requests at the beginning
                    if (!replay_fast_capacity)
                        handle_control_requests(iter, stop_token);

                    if (!replay_fast_capacity && on_iteration_start_)
                        on_iteration_start_();
                    // Manager/Python callbacks publish parameter updates via setParams().
                    // Install them before forward or optimizer work observes params_.
                    if (!replay_fast_capacity)
                        apply_pending_params_at_safe_point();

                    // Gate this step's in-place parameter writes behind in-flight model
                    // reads (viewer packs, metric renders) — GPU-side waits, ~free once
                    // the reads have retired.
                    waitForModelReaders();

                    // Python hook: iteration start (safe, pre-forward)
                    if (!replay_fast_capacity) {
                        lfs::training::HookContext ctx{
                            .iteration = get_progress_iteration(),
                            .loss = current_loss_.load(),
                            .num_gaussians = strategy_ ? reported_gaussian_count(strategy_->get_model()) : 0,
                            .is_refining = strategy_ ? strategy_->is_refining(iter) : false,
                            .trainer = this};
                        lfs::training::CommandCenter::instance().set_phase(lfs::training::TrainingPhase::IterationStart);
                        lfs::training::CommandCenter::instance().update_snapshot(
                            ctx, get_total_iterations(), is_paused_.load(), is_running_.load(), stop_requested_.load(),
                            lfs::training::TrainingPhase::IterationStart);
                        // The hook still addresses the upcoming step, even when
                        // the published progress describes the paused model.
                        ctx.iteration = iter;
                        lfs::training::ControlBoundary::instance().notify(lfs::training::ControlHook::IterationStart, ctx);
                        auto view = lfs::training::CommandCenter::instance().snapshot();
                        lfs::training::CommandCenter::instance().drain_enqueued(view);
                    }

                    // The crop box for this whole step; refine steps also get fresh score masks.
                    refresh_cropbox_snapshot();
                    if (strategy_) {
                        auto& optimizer = strategy_->get_optimizer();
                        if (strategy_->is_refining(iter)) {
                            install_cropbox_score_damping(strategy_->get_model(), optimizer);
                        } else {
                            if (optimizer.crop_score_mask().is_valid())
                                optimizer.set_crop_score_mask({});
                            if (optimizer.crop_roi_rows().is_valid())
                                optimizer.set_crop_roi_rows({}, params_.optimization.cropbox_growth_inside);
                        }
                    }
                }

                // Training step entering forward/backward/optimizer region (commands blocked)
                lfs::training::CommandCenter::instance().set_phase(lfs::training::TrainingPhase::Forward);

                // If stop requested, return Stop
                if (stop_requested_.load() || stop_token.stop_requested()) {
                    return StepDisposition::Stop;
                }

                // If paused, wait. Drain requested project snapshots at the
                // last completed iteration — the current `iter` has not run.
                while (first_view && is_paused_.load() && !stop_requested_.load() && !stop_token.stop_requested()) {
                    consume_requested_project_snapshot(
                        project_snapshot_iteration());
                    // Paused, the step's end, where its save hooks run, is not reached.
                    run_save_hooks();
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    handle_control_requests(iter, stop_token);
                }

                // Check stop again after potential pause
                if (stop_requested_.load() || stop_token.stop_requested()) {
                    return StepDisposition::Stop;
                }

                const bool in_popspa = popspa_optimizing();
                const auto popspa_params = in_popspa
                                               ? std::optional{popspa_step_parameters()}
                                               : std::nullopt;
                const auto& step_params = popspa_params ? *popspa_params : params_.optimization;
                const lfs::core::param::SchedulePolicy schedule(step_params);
                strategy_->get_model().set_antialiased(step_params.mip_filter);
                auto& gaussian_optimizer = active_gaussian_optimizer();
                if (in_popspa) {
                    gaussian_optimizer.zero_grad(iter);
                    if (ppisp_)
                        ppisp_->zero_grad();
                    if (bilateral_grid_)
                        bilateral_grid_->zero_grad();
                }

                lfs::core::Tensor* bg_ptr = nullptr;
                {
                    lfs::core::push_gpu_range("background_for_step");
                    LFS_VRAM_SCOPE("train.background");
                    LOG_VRAM_DIFF("train.background");
                    bg_ptr = &background_for_step(iter);
                    lfs::core::pop_gpu_range();
                }
                const bool in_sparsification = get_active_sparsify_steps() > 0 &&
                                               iter > get_sparsity_boundary_iteration();
                const int full_gt_h = gt_image.is_valid() && gt_image.ndim() >= 2
                                          ? static_cast<int>(gt_image.shape()[gt_image.ndim() - 2])
                                          : cam->image_height();
                const int full_gt_w = gt_image.is_valid() && gt_image.ndim() >= 2
                                          ? static_cast<int>(gt_image.shape()[gt_image.ndim() - 1])
                                          : cam->image_width();
                const bool step_skybox_active = skybox_active();
                // A skybox switched on during the run ends the curriculum for the rest of it.
                if (step_skybox_active || lidar_priors_active_ || temporal_sample)
                    coarse_curriculum_allowed_for_run_ = false;
                const bool allow_coarse = schedule.fast && coarse_curriculum_allowed_for_run_ &&
                                          training_ops_->training_image && training_ops_->training_image->downsample &&
                                          !in_popspa && !in_sparsification;
                const auto coarse_stage = allow_coarse
                                              ? schedule.coarse_stage(iter, full_gt_w, full_gt_h)
                                              : lfs::core::param::CoarseStage{.width = full_gt_w, .height = full_gt_h};
                const bool coarse_active = coarse_stage.factor > 1;
                // Also when the curriculum is off: switching it off mid-run must lift its growth cap.
                if (strategy_) {
                    strategy_->set_coarse_resolution_cap(coarse_stage.cap_fraction);
                }
                const bool coarse_phase = allow_coarse && iter < schedule.coarse_end;
                if (std::exchange(coarse_phase_active_, coarse_phase) && !coarse_phase) {
                    // Losses at two resolutions do not compare.
                    reset_camera_outlier_baseline(iter);
                    LOG_INFO("Coarse-to-fine curriculum switched to full resolution (1.0x) at iter {}", iter);
                }
                // A replay of this step starts from the prior maps as the loader delivered them.
                struct {
                    lfs::core::Tensor mask, depth, normal;
                } delivered_priors;
                const bool may_replay_step = !step_params.gut && training_ops_->fast &&
                                             training_ops_->fast->set_deferred_count &&
                                             training_ops_->fast->resolve_deferred_count;
                if (may_replay_step)
                    delivered_priors = {pipelined_mask_, pipelined_depth_, pipelined_normal_};
                const auto coarse = [&](const lfs::core::Tensor& source, const lfs::gpu_ops::DownsampleKind kind) {
                    return downsampled(*training_ops_->training_image, source, coarse_stage.height, coarse_stage.width, kind);
                };
                if (coarse_active) {
                    using enum lfs::gpu_ops::DownsampleKind;
                    gt_image = coarse(gt_image, Color);
                    if (pipelined_mask_.is_valid() && pipelined_mask_.numel() > 0)
                        pipelined_mask_ = coarse(pipelined_mask_, Mask);
                    if (pipelined_depth_.is_valid() && pipelined_depth_.numel() > 0 && !pipelined_depth_own_size_)
                        pipelined_depth_ = coarse(pipelined_depth_, Depth);
                    if (pipelined_normal_.is_valid() && pipelined_normal_.numel() > 0 && !pipelined_normal_own_size_)
                        pipelined_normal_ = coarse(pipelined_normal_, Normal);
                }
                // This view's mask at the size of this step's target; invalid without one.
                const auto step_mask = [&] {
                    auto mask = training_mask(*cam, step_params);
                    return coarse_active && mask.is_valid() ? coarse(mask, lfs::gpu_ops::DownsampleKind::Mask) : mask;
                };

                const bool rgba_solid_composite =
                    composite_target_alpha_ && pipelined_mask_.is_valid() &&
                    step_params.mask_mode == lfs::core::param::MaskMode::None &&
                    step_params.use_alpha_as_mask;
                lfs::core::Tensor bg_image;
                std::optional<BackgroundSHMask> skybox_mask;
                std::optional<BackgroundSHMask> skybox_bwd_mask;
                bool lidar_solid_labels_valid = false;
                bool sfm_seal_labels_valid = false;
                bool closed_black_skybox = false;
                bool has_external_skybox_mask = false;
                if (step_skybox_active || effective_bg_mode(step_params) != lfs::core::param::BackgroundMode::Random)
                    random_bg_buffer_ = {};
                if (!step_skybox_active || rgba_solid_composite)
                    skybox_bg_buffer_ = {};
                if (step_skybox_active) {
                    LFS_VRAM_SCOPE("train.skybox_background");
                    LOG_VRAM_DIFF("train.skybox_background");
                    // RGBA targets composited over solid background match held-out eval and avoid sky self-feedback.
                    if (!rgba_solid_composite) {
                        skybox_mask = skybox_segment_mask(*cam, step_params);
                        has_external_skybox_mask = skybox_mask.has_value();
                        skybox_bwd_mask = skybox_mask;
                        auto& skybox = ensure_skybox();
                        if (!skybox_mask && skybox.is_closed_black()) {
                            // Closed-scene skybox is mathematically invariant at [0, 0, 0]; pass solid black
                            // directly to avoid allocating and rendering a full-resolution [3, H, W] sky buffer.
                            closed_black_skybox = true;
                            skybox_bg_buffer_ = {};
                            if (!skybox_black_bg_.is_valid()) {
                                skybox_black_bg_ = lfs::core::Tensor::zeros(
                                    {3}, lfs::core::Device::GPU, lfs::core::DataType::Float32);
                            }
                            bg_ptr = &skybox_black_bg_;
                        } else {
                            // Seal foreground over achromatic black/white for the first 80% of training so
                            // gray overcast skies cannot erode gray stone/cobblestones/water, then anneal
                            // back to the real skysphere for the final 20% polish (exact train/eval parity).
                            const int total_bg_iters = get_total_iterations();
                            const bool sealing_bg_active =
                                (total_bg_iters <= 0) || (iter < (total_bg_iters * 4) / 5);
                            const bool use_lidar_solid_sky_mask =
                                lidar_priors_active_ && lidar_priors_ &&
                                (lidar_prior_step_due(iter) || !skybox.has_sky_prior());
                            const auto load_ignore_mask_for_sky = [&]() -> lfs::core::Tensor {
                                if (step_params.mask_mode != lfs::core::param::MaskMode::Ignore)
                                    return {};
                                if (!cam->has_mask() && !(step_params.use_alpha_as_mask && cam->has_alpha()))
                                    return {};
                                if (!composite_target_alpha_ && pipelined_mask_.is_valid() &&
                                    pipelined_mask_.numel() > 0) {
                                    return pipelined_mask_;
                                }
                                auto mask = cam->read_mask_prior(
                                    params_.dataset.resize_factor,
                                    params_.dataset.max_width,
                                    training_inverts_masks(step_params.mask_mode, step_params.invert_masks),
                                    step_params.mask_threshold,
                                    /*binarize=*/true);
                                if (mask.is_valid())
                                    mask.sync_to_stream(lfs::core::TensorExecutionTarget::current());
                                return mask;
                            };
                            if (!skybox_mask && use_lidar_solid_sky_mask) {
                                // Use LiDAR foreground masks to isolate skybox backward updates (so walls,
                                // foliage, and ground never pollute the SH3 sky dome) and seal ALL eroded
                                // interior foreground pixels (measured solid, enclosed holes, grazing ground,
                                // parapet shadows, water, dark alcoves, far buildings) over random background
                                // while rendering the smooth skybox behind sky silhouettes & porous twigs.
                                const auto& lidar_ops = lidar_priors_->ops();
                                auto& lidar_state = lidar_priors_->state();
                                const lfs::gpu_ops::LidarTile whole_image{.tile = {cam->image_height(), cam->image_width()}};
                                if (step_params.lidar_solid_field && lidar_priors_->has_solid_field() &&
                                    lidar_ops.project_solid_labels(
                                        lidar_state, *cam, whole_image, skybox.up_axis(), gt_image,
                                        {.foreground = lidar_fg_mask_,
                                         .backward_mask = lidar_fg_bwd_mask_,
                                         .behind_porous = lidar_behind_porous_mask_,
                                         .solid_depth = lidar_solid_depth_buffer_})) {
                                    // Refine the sky backward mask before the foreground seal is built, so that its
                                    // -2 sentinels for open sky require a 5x5 window of final open-sky (0) pixels and
                                    // never carve distant buildings.
                                    if (pipelined_depth_.is_valid() && pipelined_depth_.numel() > 0 &&
                                        lidar_fg_bwd_mask_.is_valid() && lidar_fg_bwd_mask_.numel() > 0) {
                                        lfs::core::Tensor mono_sky_depth = pipelined_depth_;
                                        if (mono_sky_depth.ndim() == 3 && mono_sky_depth.shape()[0] == 1)
                                            mono_sky_depth = mono_sky_depth.squeeze(0);
                                        if (mono_sky_depth.device() != lfs::core::Device::GPU)
                                            mono_sky_depth = mono_sky_depth.gpu();
                                        if (!mono_sky_depth.is_contiguous())
                                            mono_sky_depth = mono_sky_depth.contiguous();
                                        const int full_h = cam->image_height();
                                        const int full_w = cam->image_width();
                                        if (mono_sky_depth.ndim() == 2) {
                                            if (pipelined_depth_own_size_) {
                                                mono_sky_depth = lfs::core::fit_image_prior(
                                                    mono_sky_depth, pipelined_prior_target_height_,
                                                    pipelined_prior_target_width_, full_h, full_w, /*normal=*/false);
                                            } else if (mono_sky_depth.shape()[0] != static_cast<size_t>(full_h) ||
                                                       mono_sky_depth.shape()[1] != static_cast<size_t>(full_w)) {
                                                mono_sky_depth = lfs::core::fit_image_prior(
                                                    mono_sky_depth,
                                                    static_cast<int>(mono_sky_depth.shape()[0]),
                                                    static_cast<int>(mono_sky_depth.shape()[1]),
                                                    full_h, full_w, /*normal=*/false);
                                            }
                                            lidar_ops.refine_sky_mask(mono_sky_depth, lidar_fg_bwd_mask_, /*erode=*/2);
                                        }
                                    }
                                    lidar_ops.foreground_seal(
                                        lidar_solid_depth_buffer_, lidar_fg_mask_, lidar_fg_bwd_mask_,
                                        lidar_solid_only_mask_, lidar_seal_depth_buffer_);
                                    if (const auto ignore_mask = load_ignore_mask_for_sky(); ignore_mask.is_valid()) {
                                        lidar_ops.apply_ignore_mask(
                                            ignore_mask, /*segment_and_ignore=*/false,
                                            &lidar_fg_bwd_mask_, &lidar_seal_depth_buffer_,
                                            &lidar_solid_depth_buffer_);
                                    }
                                    if (sealing_bg_active &&
                                        lidar_solid_only_mask_.is_valid() && lidar_solid_only_mask_.numel() > 0) {
                                        skybox_mask = BackgroundSHMask{
                                            .mask = lidar_solid_only_mask_,
                                            .segment_and_ignore = false};
                                    }
                                    skybox_bwd_mask = BackgroundSHMask{
                                        .mask = lidar_fg_bwd_mask_,
                                        .segment_and_ignore = false};
                                    lidar_solid_labels_valid = true;
                                } else if (lidar_ops.foreground_sky_mask(
                                               lidar_state, *cam, whole_image, skybox.up_axis(), gt_image,
                                               lidar_fg_mask_)) {
                                    if (const auto ignore_mask = load_ignore_mask_for_sky(); ignore_mask.is_valid()) {
                                        lidar_ops.apply_ignore_mask(
                                            ignore_mask, /*segment_and_ignore=*/false,
                                            &lidar_fg_mask_, nullptr, nullptr);
                                    }
                                    skybox_bwd_mask = BackgroundSHMask{
                                        .mask = lidar_fg_mask_,
                                        .segment_and_ignore = false};
                                }
                            } else if (!skybox_mask && !use_lidar_solid_sky_mask && (skybox.has_sky_prior() || skybox.has_sfm_support())) {
                                // SfM 3-state foreground/sky separation: seal eroded FG (ground, objects,
                                // mountains, valley fog) over random background, block all non-sky gradients
                                // into BackgroundSH backward, and keep silhouettes/clouds clean over sky.
                                const auto ignore_mask = load_ignore_mask_for_sky();
                                if (skybox.build_sfm_sky_masks(
                                        *cam, gt_image, sfm_fg_seal_mask_, sfm_fg_bwd_mask_,
                                        sfm_seal_depth_buffer_, ignore_mask)) {
                                    if (sealing_bg_active) {
                                        skybox_mask = BackgroundSHMask{
                                            .mask = sfm_fg_seal_mask_,
                                            .segment_and_ignore = false};
                                    }
                                    skybox_bwd_mask = BackgroundSHMask{
                                        .mask = sfm_fg_bwd_mask_,
                                        .segment_and_ignore = false};
                                    sfm_seal_labels_valid = true;
                                }
                            }
                            bg_image = get_skybox_background_for_camera(
                                *cam, iter, skybox_mask ? &*skybox_mask : nullptr);
                        }
                    }
                } else if (const auto eff_bg_mode = effective_bg_mode(step_params);
                           eff_bg_mode == lfs::core::param::BackgroundMode::Image) {
                    LFS_VRAM_SCOPE("train.background_image");
                    LOG_VRAM_DIFF("train.background_image");
                    bg_image = get_background_image_for_camera(
                        coarse_active ? coarse_stage.width : cam->image_width(),
                        coarse_active ? coarse_stage.height : cam->image_height());
                } else if (eff_bg_mode == lfs::core::param::BackgroundMode::Random) {
                    LFS_VRAM_SCOPE("train.random_background");
                    LOG_VRAM_DIFF("train.random_background");
                    bg_image = get_random_background_for_camera(
                        coarse_active ? coarse_stage.width : cam->image_width(),
                        coarse_active ? coarse_stage.height : cam->image_height(),
                        iter);
                }
                if (!lidar_solid_labels_valid) {
                    lidar_solid_depth_buffer_ = {};
                    lidar_seal_depth_buffer_ = {};
                }
                if (!sfm_seal_labels_valid)
                    sfm_seal_depth_buffer_ = {};
                lfs::core::Tensor& bg = *bg_ptr;

                // Per-camera maps cached from the target must not see a per-iteration background.
                const lfs::core::Tensor source_gt = gt_image;
                lfs::core::Tensor stable_gt = gt_image;
                if (rgba_solid_composite) {
                    const lfs::core::Tensor& composite_bg =
                        step_skybox_active
                            ? background_
                            : (bg_image.is_valid() ? bg_image : bg);
                    gt_image = composite_over_background(gt_image, pipelined_mask_, composite_bg);
                    stable_gt = composite_over_background(source_gt, pipelined_mask_, background_);
                }

                const bool fastgs_path = !step_params.gut;
                const bool temporal_fastgs = fastgs_path && temporal_sample.has_value();
                if (fastgs_path && (!training_ops_->fast || !fast_saved_.backend))
                    return fast_raster_error({.message = "Fast raster ops are not available"});
                if (!fastgs_path && (!training_ops_->gsplat || !gsplat_saved_.backend))
                    return gsplat_raster_error({.message = "Gsplat raster ops are not available"});

                if (!loss_accumulator_.is_valid()) {
                    loss_accumulator_ = core::Tensor::zeros({1}, core::Device::GPU);
                } else {
                    loss_accumulator_.zero_();
                }
                if (live_vram_profiler_enabled() && strategy_) {
                    record_splat_vram_breakdown(strategy_->get_model());
                    record_optimizer_vram_breakdown(gaussian_optimizer);
                    publish_training_state_ledger(strategy_->get_model(),
                                                  &gaussian_optimizer);
                    record_vram_tensor("train.persistent", "loss_accumulator", loss_accumulator_);
                    record_vram_tensor("train.persistent", "pipelined_mask", pipelined_mask_);
                    record_vram_tensor("train.persistent", "pipelined_depth", pipelined_depth_);
                    record_vram_tensor("train.persistent", "pipelined_normal", pipelined_normal_);
                    record_vram_tensor("train.persistent", "background", background_);
                    record_vram_tensor("train.persistent", "background_mix", bg_mix_buffer_);
                    record_vram_tensor("train.persistent", "background_image_base", bg_image_base_);
                    record_vram_tensor("train.persistent", "background_skybox", skybox_bg_buffer_);
                    record_vram_current("train.persistent", "background_image_cache", bg_image_cache_bytes_);
                    record_pipeline_vram_breakdown(getActiveImageLoader());
                }
                auto& loss_tensor_gpu = loss_accumulator_;
                lfs::core::Tensor image_loss_gpu;   // without priors and regularizers
                lfs::core::Tensor mask_penalty_gpu; // the part of it that is no photometric loss
                RenderOutput r_output;
                r_output.camera = cam;
                r_output.target_image = gt_image;
                r_output.stable_target_image = stable_gt;
                auto* fit = !coarse_active && calibration_correction_ && step_params.calibration_correction &&
                                    iter >= schedule.calibration_correction_start
                                ? calibration_correction_.get()
                                : nullptr;
                int tiles_processed = 0;
                bool deferred_fast_count = false;
                bool retry_fast_capacity = false;
                bool resolved_fast_has_work = true;
                bool popspa_empty_view = false;

                // Determine controller phase before render (does not depend on render results)
                const bool known_ppisp_camera = ppisp_ && ppisp_->is_known_camera(cam->camera_id());
                const int ppisp_cam_idx = known_ppisp_camera ? ppisp_->camera_index(cam->camera_id()) : -1;
                const int ppisp_activation_step = schedule.ppisp_controller_start;
                const bool ppisp_frozen = in_popspa || is_ppisp_frozen();
                const bool in_controller_phase = ppisp_controller_pool_ && known_ppisp_camera &&
                                                 step_params.ppisp_use_controller &&
                                                 !ppisp_frozen &&
                                                 step_params.ppisp_freeze_gaussians_on_distill &&
                                                 iter >= ppisp_activation_step &&
                                                 ppisp_cam_idx >= 0 &&
                                                 ppisp_cam_idx < ppisp_controller_pool_->num_cameras();
                const bool freeze_gaussians_this_iter = ppisp_controller_pool_ &&
                                                        step_params.ppisp_use_controller &&
                                                        step_params.ppisp_freeze_gaussians_on_distill &&
                                                        iter >= ppisp_activation_step;
                const bool use_pixel_error_densification =
                    !in_popspa && iter < static_cast<int>(step_params.stop_refine) &&
                    ((step_params.strategy == "mcmc") ||
                     (step_params.strategy == "igs+") ||
                     (core::param::is_mrnf_strategy(step_params.strategy) &&
                      step_params.use_error_map));
                const bool use_ssim_error = use_pixel_error_densification;
                const auto charts = parent_charts_.find(cam->photograph_uid());
                const core::UndistortParams* view_lens = nullptr;
                int face_index = 0;
                if (charts != parent_charts_.end()) {
                    auto& group = charts->second;
                    face_index = std::ranges::find(group.views, cam->uid()) - group.views.begin();
                    view_lens = &group.lenses.at(face_index);
                    if (std::ranges::any_of(group.cameras, [&](const auto* view) {
                            return view->has_mask() || (step_params.use_alpha_as_mask && view->has_alpha());
                        }))
                        update_mask_area(group, step_params);
                    else {
                        group.mask_revisions.clear();
                        group.retained_scale = 1;
                    }
                    blur_sigma_ = !in_popspa && core::param::is_mrnf_strategy(step_params.strategy) && step_params.lambda_dssim > 0 ? kernels::parent_blur_sigma(group.lenses.front().dst_fx) : 0.f;
                } else
                    select_blur_tolerant_ssim(step_params, gt_image, in_popspa);
                DensificationType densification_type = DensificationType::None;
                if (!in_popspa && step_params.strategy == "mcmc")
                    densification_type = DensificationType::MCMC;
                else if (!in_popspa && core::param::is_mrnf_strategy(step_params.strategy))
                    densification_type = DensificationType::MRNF;
                const bool update_gaussians_this_iter = !freeze_gaussians_this_iter;
                // The field is applied whenever it is active, but follows the photos only while the splats do: while
                // they are frozen for the controller distillation or sparsified, it would absorb their error instead.
                auto* const learning_fit = update_gaussians_this_iter && !in_sparsification ? fit : nullptr;
                // The sky follows the photos under the same rule (closed-black locks are invariant).
                // Fail closed whenever an expected external segment mask failed to load OR when an
                // unmasked view in a mixed dataset lacks a geometric (LiDAR/SfM) backward mask.
                const bool expected_external_skybox_mask =
                    step_skybox_active &&
                    (step_params.mask_mode == lfs::core::param::MaskMode::Segment ||
                     step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore) &&
                    cam && (cam->has_mask() || (step_params.use_alpha_as_mask && cam->has_alpha()));
                const bool skybox_mask_unprotected =
                    step_skybox_active && !has_external_skybox_mask && !skybox_bwd_mask.has_value() &&
                    (expected_external_skybox_mask || any_skybox_segment_masks());
                const bool skybox_learns = update_gaussians_this_iter && !in_sparsification && !in_popspa &&
                                           step_skybox_active &&
                                           !closed_black_skybox &&
                                           !skybox_mask_unprotected;
                const bool run_fastgs_gaussian_backward =
                    fastgs_path &&
                    update_gaussians_this_iter;

                bool fastgs_strategy_hooks_at_start = replay_fast_capacity;
                const bool refining_this_step =
                    update_gaussians_this_iter && strategy_ && strategy_->is_refining(iter);
                const bool morton_due = update_gaussians_this_iter && morton_reorder_due(iter);
                const auto elongation_clamp = [&](const float min_thickness_ratio) {
                    return ElongationClamp{
                        .epoch = mutation_epoch_,
                        .iter = iter,
                        .max_ratio = step_params.max_elongation_ratio,
                        .min_thickness = min_thickness_ratio,
                        .crop_frozen = strategy_->get_optimizer().cropbox_lr_scale() == 0.0f,
                        .has_frozen = strategy_->get_model().has_frozen_ranges(),
                    };
                };
                // Whether the previous step ended on this same elongation clamp and committed nothing since, so that
                // repeating it changes nothing. Callers rule out what this step itself did to the scales.
                const std::uint64_t epoch_before_step_writes = mutation_epoch_;
                const auto elongation_still_clamped = [&](const float min_thickness_ratio) {
                    auto expected = elongation_clamp(min_thickness_ratio);
                    expected.epoch = epoch_before_step_writes;
                    expected.iter = iter - 1;
                    return last_elongation_clamp_ == expected;
                };
                // Strategy hooks also mutate Gaussians through refinement, decay and SH updates.
                if (fastgs_path && !temporal_fastgs && update_gaussians_this_iter && !in_sparsification && !replay_fast_capacity) {
                    current_phase = StepPhase::RefinementCommit;
                    LFS_VRAM_SCOPE("train.strategy.fastgs_pre_step");
                    LOG_VRAM_DIFF("train.strategy.fastgs_pre_step");
                    strategy_->pre_step(iter, r_output);

                    // Only exclude the render thread when this step actually mutates model
                    // topology (grow/prune → tensor reallocation, moving pointers). In-place
                    // parameter updates are ordered against the viewer's reads by the
                    // CUDA↔Vulkan interop semaphore, so render_mutex_ is redundant there.
                    // Holding it every iteration deadlocks at startup: the render holds a
                    // read-lock across its synchronous GPU readback while waiting for the
                    // first step's output, which this write-lock — taken before that step —
                    // blocks. See trainer.cpp step() lock below; both must be gated.
                    std::unique_lock<std::shared_mutex> lock(render_mutex_, std::defer_lock);
                    const bool refining = refining_this_step;
                    const bool need_exclusive =
                        refining || morton_due || sky_floater_prune_due(iter, refining, step_params);
                    if (need_exclusive) {
                        lock.lock();
                    }
                    // One-lock complete: exclusive render_mutex_ already bars new
                    // shared live-model readers. Also hold combined_model_mutex so
                    // any rebuild that started before exclusive cannot re-enter
                    // (or finish late) across float-workspace swap + trim.
                    std::unique_lock<std::mutex> combined_model_lock;
                    if (need_exclusive && scene_) {
                        combined_model_lock = scene_->acquireCombinedModelExclusive();
                    }
                    // Drain in-flight reader events immediately before post_backward's
                    // in-place writes — not only at the loop top — so the trainer stream
                    // is ordered after any read that began mid-step, collapsing the
                    // reader↔writer overlap to a sub-microsecond CPU window. The
                    // exclusive lock (when refining) additionally bars new readers.
                    waitForModelReaders();
                    // Single-buffer q16 commit into the live exportable block: drop
                    // Keep the Vulkan import absent throughout the densification window.
                    struct DensifyBarrierGuard {
                        Trainer* self = nullptr;
                        bool held = false;
                        explicit DensifyBarrierGuard(Trainer* t, bool need) : self(t) {
                            if (need && self) {
                                const auto result = self->beginExportableDensifyBarrier();
                                if (result == ExportableDensifyBarrierBegin::Failed) {
                                    throw std::runtime_error(
                                        "Failed to begin exportable densify barrier");
                                }
                                held = result == ExportableDensifyBarrierBegin::Acquired;
                            }
                        }
                        ~DensifyBarrierGuard() {
                            if (held && self) {
                                (void)self->endExportableDensifyBarrier();
                            }
                        }
                        DensifyBarrierGuard(const DensifyBarrierGuard&) = delete;
                        DensifyBarrierGuard& operator=(const DensifyBarrierGuard&) = delete;
                    } densify_barrier(this, need_exclusive);
                    // Nested LiveModelMutationGuard inside ensure/commit must no-op.
                    struct RefiningMutationMark {
                        explicit RefiningMutationMark(bool on) {
                            if (on) {
                                mark_live_model_mutation_lock_held(true);
                            }
                            on_ = on;
                        }
                        ~RefiningMutationMark() {
                            if (on_) {
                                mark_live_model_mutation_lock_held(false);
                            }
                        }
                        bool on_ = false;
                    } refining_mutation_mark(need_exclusive);
                    auto& model = strategy_->get_model();
                    const size_t model_size_before = static_cast<size_t>(model.size());
                    ++mutation_epoch_;
                    persistent_commit = true;
                    if (need_exclusive && iter > 1) {
                        settle_model();
                        if (lidar_priors_active_ && lidar_priors_ && refining && iter >= 200 &&
                            !step_params.geometry_frozen()) {
                            const int total_iters = get_total_iterations();
                            const int stop_refine_iter = static_cast<int>(step_params.stop_refine);
                            const int start_refine_iter = static_cast<int>(step_params.start_refine);
                            // Run periodic free-space sweeps through stop_refine:
                            //   0-12%: opaque + translucent carving + lobe overhang trim
                            //  12-60%: translucent/medium-opacity (<0.85) carving + lobe trim (zero holes on solid surfaces)
                            //  60%-stop_refine: translucent haze-only (<0.70) sweep so late MRNF noise never builds ground fog.
                            const int sweep_end_iter = stop_refine_iter;
                            const int mid_sweep_end = std::max(start_refine_iter, (total_iters * 60) / 100);
                            const int sweep_interval = std::max(500, total_iters / 15);
                            const bool sweep_due =
                                train_dataset_ &&
                                (iter >= start_refine_iter) &&
                                (iter <= sweep_end_iter) &&
                                (iter - last_freespace_sweep_iter_ >= sweep_interval);
                            const size_t shell_killed = enforce_lidar_support_shell(step_params, iter, sweep_due);
                            size_t sweep_killed = 0;
                            if (sweep_due) {
                                lfs::core::Tensor fs_frozen;
                                if (model.has_frozen_ranges()) {
                                    fs_frozen = make_frozen_mask(model, static_cast<size_t>(model.size()),
                                                                 model.opacity_raw().device());
                                }
                                const std::array<float, 3> sky_up =
                                    skybox_ ? skybox_->up_axis()
                                            : (cached_lidar_up_axis_ ? *cached_lidar_up_axis_
                                                                     : std::array<float, 3>{0.0f, -1.0f, 0.0f});
                                const bool clamp_phase = lidar_surface_clamp_active(iter);
                                const bool trim_lobes = (iter <= mid_sweep_end);
                                const float max_logit =
                                    clamp_phase ? 10.0f
                                                : (iter <= mid_sweep_end ? 1.734601f : 0.847298f);
                                sweep_killed = lidar_priors_->ops().sweep_freespace(
                                    lidar_priors_->state(), train_dataset_->get_cameras(), model.means(),
                                    model.opacity_raw(), fs_frozen, model.deleted(),
                                    trim_lobes ? &model.scaling_raw() : nullptr,
                                    trim_lobes ? &model.rotation_raw() : nullptr,
                                    {.max_views = 96,
                                     .max_dim = 512,
                                     .min_violations = 3,
                                     .logit_penalty = 16.0f,
                                     .up = sky_up,
                                     .virtual_raised = true,
                                     .carve_opaque = clamp_phase,
                                     .max_logit = max_logit});
                                last_freespace_sweep_iter_ = iter;
                            }
                            if (shell_killed > 0 || sweep_killed > 0) {
                                LOG_INFO("LiDAR support/free-space carve at iter {}: shell_killed={}, sweep_killed={}",
                                         iter, shell_killed, sweep_killed);
                            }
                        }
                        spend_sky_votes(iter, refining, step_params);
                        if (refining && !pending_void_log_scales_.empty()) {
                            (void)strategy_->replace_lowest_opacity_with_seeds(
                                pending_void_means_, pending_void_colors_, pending_void_log_scales_, /*opacity=*/0.25f);
                            pending_void_means_.clear();
                            pending_void_colors_.clear();
                            pending_void_log_scales_.clear();
                        }
                    }
                    post_backward_or_undo(iter, r_output, refine_undone);
                    if (skybox_ && (refining || (!lidar_priors_active_ && morton_due)))
                        skybox_->sky_votes().views = 0;
                    const float step_flatness_ratio =
                        effective_lidar_flatness_ratio(iter, step_params.max_flatness_ratio);
                    const bool planarity_gated_flatness =
                        lidar_priors_active_ && lidar_priors_ && lidar_priors_->has_support_shell();
                    enforce_model_flatness(
                        model,
                        step_flatness_ratio,
                        planarity_gated_flatness ? &lidar_priors_->masks().flat_class : nullptr,
                        planarity_gated_flatness);
                    maybe_morton_reorder(iter);
                    if (need_exclusive && lidar_priors_active_ && lidar_priors_ && refining && iter >= 200) {
                        (void)enforce_lidar_support_shell(step_params, iter, /*readback_count=*/false);
                    }
                    const float start_min_thickness = nonplanar_min_thickness_ratio(
                        step_params.max_elongation_ratio,
                        step_params.max_flatness_ratio,
                        planarity_gated_flatness);
                    const bool skip_pre_step_elongation =
                        elongation_still_clamped(start_min_thickness) &&
                        !need_exclusive && !refining && !refine_undone &&
                        !(step_flatness_ratio > 0.0f && step_flatness_ratio < 1.0f) &&
                        static_cast<size_t>(model.size()) == model_size_before;
                    if (!skip_pre_step_elongation) {
                        enforce_model_elongation(
                            model, &strategy_->get_optimizer(),
                            step_params.max_elongation_ratio,
                            start_min_thickness,
                            planarity_gated_flatness ? &lidar_priors_->masks().planar_surfel : nullptr,
                            planarity_gated_flatness);
                    }
                    fastgs_strategy_hooks_at_start = true;

                    if (static_cast<size_t>(model.size()) != model_size_before) {
                        // Defer topology fan-out until the densify barrier stabilizes
                        // exportable q16 so cache rebuilds cannot race the next forward.
                        if (!refining) {
                            syncTrainingSceneTopology(scene_, model, /*notify_viewport=*/false);
                        }
                    }
                    if (auto result = ensureModelTensorAllocatorStorage(model, "fastgs strategy post_backward"); !result) {
                        return lfs::from_legacy_expected<StepDisposition>(
                                   std::unexpected(result.error()),
                                   lfs::LegacyErrorContext{
                                       .code = lfs::ErrorCode::Internal,
                                       .domain = lfs::ErrorDomain::Training,
                                       .operation = "ensure model tensor allocator storage (fastgs post_backward)",
                                       .source = LFS_SOURCE_SITE_CURRENT(),
                                   })
                            .error();
                    }
                    // Readers can re-acquire the shared lock the moment the
                    // exclusive lock drops — re-mark consistency before that.
                    // densify_barrier dtor re-imports Vulkan before lock release.
                    if (lock.owns_lock()) {
                        current_phase = StepPhase::Publish;
                        recordParamsReady();
                    }
                    if (refining) {
                        training_session_ops().resize_arena("B1 refine", false);
                    }
                    // densify_barrier dtor runs when leaving this block — topology
                    // fan-out only after q16 commit is stable (see defer above).
                }
                if (fastgs_strategy_hooks_at_start && refining_this_step && !in_sparsification) {
                    // Post-barrier topology publish (deferred from inside densify).
                    auto& model_after = strategy_->get_model();
                    syncTrainingSceneTopology(scene_, model_after, /*notify_viewport=*/false);
                }

                const bool lidar_stride_hit =
                    pipelined_prior_step_hint_.value_or((iter % kLidarPriorStride) == 0);
                const bool normal_supervision_started =
                    !in_popspa && normal_supervision_active(iter) &&
                    (!lidar_priors_active_ || lidar_stride_hit);
                bool skybox_grad_accumulated = false;
                if (skybox_learns && skybox_)
                    skybox_->zero_grad();

                FastGSFusedExtraGradients fused_extra_gradients;
                FastGSColorVarianceLoss color_variance;
                // With a crop box, the reported loss measures the image inside the box: on readback
                // iterations the whole-image terms are swapped for the same terms over the box.
                lfs::core::Tensor reported_image_loss;
                lfs::core::Tensor region_image_loss;
                if (run_fastgs_gaussian_backward && step_params.color_variance_weight_at(iter) > 0.0f) {
                    lfs::core::Tensor cv_loss;
                    if (is_loss_readback_iteration(iter)) {
                        if (!color_variance_loss_.is_valid())
                            color_variance_loss_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::GPU);
                        color_variance_loss_.zero_();
                        cv_loss = color_variance_loss_;
                    }
                    color_variance = {std::move(cv_loss),
                                      step_params.color_variance_weight_at(iter) * (temporal_fastgs ? view_weight : 1.f)};
                }
                if (fastgs_path && core::param::is_mrnf_strategy(params_.optimization.strategy) &&
                    params_.optimization.opacity_decay_rendered_only) {
                    fused_extra_gradients.rendered_count = strategy_->rendered_support_counts();
                    assert(fused_extra_gradients.rendered_count.ndim() == 1 &&
                           fused_extra_gradients.rendered_count.numel() == strategy_->get_model().size());
                }
                if (fastgs_path && !in_popspa) {
                    auto peak = strategy_->blend_peak_scratch(iter);
                    if (peak.is_valid() && peak.dtype() == lfs::core::DataType::Float32 &&
                        peak.numel() == static_cast<size_t>(strategy_->get_model().size())) {
                        fused_extra_gradients.blend_peak = std::move(peak);
                    }
                }
                fused_extra_gradients.reg_rendered_only =
                    fastgs_path && !in_popspa && strategy_->regularize_rendered_only();
                if (pose_refinement_ && run_fastgs_gaussian_backward)
                    pose_refinement_->bind_gradients(fused_extra_gradients, iter);
                lfs::core::Tensor edge_score_scratch;
                lfs::core::Tensor edge_weight_map;
                lfs::core::Tensor fused_scale_reg_loss_gpu;
                lfs::core::Tensor fused_opacity_reg_loss_gpu;
                lfs::core::Tensor fused_erank_reg_loss_gpu;
                lfs::core::Tensor fused_dc_reg_loss_gpu;
                lfs::core::Tensor fused_sh_rest_reg_loss_gpu;
                lfs::core::Tensor sparsity_loss_gpu;
                const bool run_gut_gaussian_backward =
                    step_params.gut && update_gaussians_this_iter;
                if (run_fastgs_gaussian_backward || run_gut_gaussian_backward) {
                    auto& model = strategy_->get_model();
                    edge_score_scratch = in_popspa ? lfs::core::Tensor{} : strategy_->edge_score_scratch(iter);
                    if (edge_score_scratch.is_valid() &&
                        edge_score_scratch.dtype() == lfs::core::DataType::Float32 &&
                        edge_score_scratch.numel() == static_cast<size_t>(model.size())) {
                        const auto mask_mode = params_.optimization.mask_mode;
                        const bool mask_excludes_pixels =
                            (mask_mode == lfs::core::param::MaskMode::Segment ||
                             mask_mode == lfs::core::param::MaskMode::Ignore ||
                             mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore) &&
                            (cam->has_mask() || (params_.optimization.use_alpha_as_mask && cam->has_alpha()));
                        edge_weight_map =
                            get_edge_weight_map(source_gt, mask_excludes_pixels ? step_mask() : lfs::core::Tensor{});
                        edge_weight_scoring_active_ = true;
                    } else if (edge_weight_scoring_active_) {
                        clearEdgeWeightCache();
                    }
                } else if (edge_weight_scoring_active_) {
                    clearEdgeWeightCache();
                }
                if (fastgs_path) {
                    LFS_VRAM_SCOPE("train.regularizers.fastgs_forward_only");
                    LOG_VRAM_DIFF("train.regularizers.fastgs_forward_only");
                    auto& model = strategy_->get_model();
                    const auto& fast_ops = *training_ops_->fast;
                    if (run_fastgs_gaussian_backward) {
                        if (edge_weight_scoring_active_) {
                            fused_extra_gradients.edge_weight_map = edge_weight_map;
                            fused_extra_gradients.edge_scores = edge_score_scratch;
                        }
                        const float regularizer_weight = temporal_fastgs ? view_weight : 1.f;
                        const bool log_scale_reg = core::param::is_mrnf_strategy(step_params.strategy);
                        const float scale_weight = step_params.scale_reg_at(iter) * regularizer_weight;
                        fused_extra_gradients.scale_reg_weight = scale_weight;
                        fused_extra_gradients.scale_reg_log = log_scale_reg;
                        fused_extra_gradients.scale_reg_normalizer =
                            log_scale_reg ? train_frame_scale_ : 1.0f;
                        fused_extra_gradients.erank_reg_weight = step_params.erank_reg * regularizer_weight;
                        fused_extra_gradients.dc_reg_weight = step_params.dc_reg * regularizer_weight;
                        fused_extra_gradients.sh_rest_reg_weight = step_params.sh_rest_reg * regularizer_weight;
                        fused_extra_gradients.sh_rest_band_weighted = fast_ops.sh_rest_band_weights && step_params.use_lidar_priors;
                        if (fast_ops.splat_zones && !in_popspa && !in_sparsification &&
                            lidar_priors_active_ && lidar_priors_) {
                            const auto& zone_flags = lidar_priors_->masks().zone_flags;
                            if (zone_flags.is_valid() && zone_flags.numel() == static_cast<size_t>(model.size()))
                                fused_extra_gradients.splat_zones = zone_flags;
                        }
                        if (fastgs_path && !in_popspa && !in_sparsification &&
                            core::param::is_mrnf_strategy(step_params.strategy) &&
                            (iter < static_cast<int>(step_params.stop_refine) || step_params.use_lidar_priors)) {
                            const float vis_scale = schedule.ramp_scale;
                            const int vis_reg_start = std::max(1, static_cast<int>(std::lround(3000.0f * vis_scale)));
                            const int vis_reg_end = std::max(vis_reg_start + 1, static_cast<int>(std::lround(7000.0f * vis_scale)));
                            float vis_ramp = 0.0f;
                            if (iter >= vis_reg_end) {
                                vis_ramp = 1.0f;
                            } else if (iter > vis_reg_start) {
                                vis_ramp = static_cast<float>(iter - vis_reg_start) /
                                           static_cast<float>(vis_reg_end - vis_reg_start);
                            }
                            const float post_refine_ent_scale =
                                (iter >= static_cast<int>(step_params.stop_refine)) ? 0.20f : 1.0f;
                            const float post_refine_sky_scale =
                                (iter >= static_cast<int>(step_params.stop_refine)) ? 0.50f : 1.0f;
                            if (vis_ramp > 0.0f) {
                                if (fast_ops.opacity_entropy) {
                                    fused_extra_gradients.vis_opacity_entropy_reg_weight =
                                        step_params.vis_opacity_entropy_reg * vis_ramp * post_refine_ent_scale * regularizer_weight;
                                }
                                if (fast_ops.sky_nullspace && skybox_learns && skybox_ && !skybox_disable_nullspace_reg_ &&
                                    step_params.sky_nullspace_reg > 0.0f &&
                                    skybox_->values().is_valid()) {
                                    auto& sky = fused_extra_gradients.sky;
                                    sky.weight = step_params.sky_nullspace_reg * vis_ramp * post_refine_sky_scale;
                                    sky.sh = skybox_->values();
                                    sky.sh_degree = skybox_->degree();
                                    sky.up = skybox_->up_axis();
                                    sky.capture_center = sky_capture_center_;
                                    sky.capture_radius = sky_capture_radius_;
                                    if (lidar_priors_active_ && lidar_priors_) {
                                        const auto& measured = lidar_priors_->masks().core;
                                        if (measured.is_valid() && measured.numel() == static_cast<size_t>(model.size()))
                                            sky.exclude = measured;
                                    }
                                    if (lidar_solid_labels_valid && lidar_fg_mask_.is_valid() &&
                                        lidar_fg_mask_.ndim() == 2) {
                                        sky.render_mask = lidar_fg_mask_;
                                        if (lidar_fg_bwd_mask_.is_valid() &&
                                            lidar_fg_bwd_mask_.numel() == lidar_fg_mask_.numel())
                                            sky.backward_mask = lidar_fg_bwd_mask_;
                                    } else if (sfm_seal_labels_valid && sfm_fg_bwd_mask_.is_valid() &&
                                               sfm_fg_bwd_mask_.ndim() == 2) {
                                        sky.render_mask = sfm_fg_bwd_mask_;
                                        sky.backward_mask = sfm_fg_bwd_mask_;
                                    }
                                }
                            }
                        }
                        const float dc_step_scale = schedule.ramp_scale;
                        const int depth_coherence_start_iter = std::max(
                            1, static_cast<int>(std::lround((lidar_priors_active_ ? 1000.0f : 3000.0f) * dc_step_scale)));
                        constexpr int kDepthCoherenceStride = 4;
                        const bool depth_coherence_stride_due =
                            (lidar_priors_active_ && lidar_depth_prior_active(iter))
                                ? lidar_prior_step_due(iter)
                                : ((iter % kDepthCoherenceStride) == 0);
                        const bool depth_coherence_active =
                            fast_ops.depth_coherence && !in_popspa && !in_sparsification &&
                            step_params.depth_coherence_reg > 0.0f &&
                            iter >= depth_coherence_start_iter &&
                            depth_coherence_stride_due;
                        if (depth_coherence_active) {
                            // Runs every kDepthCoherenceStride steps; scale by stride so the
                            // step-averaged depth gradient matches depth_coherence_reg.
                            const float dc_post_scale =
                                (lidar_priors_active_ && iter >= static_cast<int>(step_params.stop_refine)) ? 0.50f : 1.0f;
                            fused_extra_gradients.coherence.weight =
                                step_params.depth_coherence_reg * static_cast<float>(kDepthCoherenceStride) *
                                dc_post_scale * regularizer_weight;
                        }
                        // Temporal opacity is regularized on the canonical model.
                        fused_extra_gradients.opacity_reg_weight =
                            temporal_fastgs ? 0.0f : step_params.opacity_reg;
                        if (normal_supervision_started) {
                            fused_extra_gradients.flatten_reg_weight = step_params.normal_flatten_weight * regularizer_weight;
                        }
                        // Fused backward owns regularization accumulation, avoiding
                        // separate full-N kernels and their temporary allocations.
                        // Loss-only regularization scalars are only consumed on
                        // readback iterations, so skip zeroing and reductions on
                        // other steps.
                        const bool need_reg_loss_scalars = is_loss_readback_iteration(iter);
                        if (need_reg_loss_scalars && scale_weight > 0.0f) {
                            if (!fused_scale_reg_loss_.is_valid()) {
                                fused_scale_reg_loss_ = lfs::core::Tensor::zeros(
                                    {1}, lfs::core::Device::GPU);
                            }
                            fused_scale_reg_loss_.zero_();
                            fused_extra_gradients.scale_reg_loss = fused_scale_reg_loss_;
                            fused_scale_reg_loss_gpu = fused_scale_reg_loss_;
                        }
                        if (need_reg_loss_scalars && step_params.erank_reg > 0.0f) {
                            if (!fused_erank_reg_loss_.is_valid())
                                fused_erank_reg_loss_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::GPU);
                            fused_erank_reg_loss_.zero_();
                            fused_erank_reg_loss_gpu = fused_erank_reg_loss_;
                            fused_extra_gradients.erank_reg_loss = fused_erank_reg_loss_;
                        }
                        if (need_reg_loss_scalars && step_params.dc_reg > 0.0f) {
                            if (!fused_dc_reg_loss_.is_valid())
                                fused_dc_reg_loss_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::GPU);
                            fused_dc_reg_loss_.zero_();
                            fused_dc_reg_loss_gpu = fused_dc_reg_loss_;
                            fused_extra_gradients.dc_reg_loss = fused_dc_reg_loss_;
                        }
                        if (need_reg_loss_scalars && step_params.sh_rest_reg > 0.0f && model.get_active_sh_degree() > 0) {
                            if (!fused_sh_rest_reg_loss_.is_valid())
                                fused_sh_rest_reg_loss_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::GPU);
                            fused_sh_rest_reg_loss_.zero_();
                            fused_sh_rest_reg_loss_gpu = fused_sh_rest_reg_loss_;
                            fused_extra_gradients.sh_rest_reg_loss = fused_sh_rest_reg_loss_;
                        }
                        if (need_reg_loss_scalars && fused_extra_gradients.opacity_reg_weight > 0.0f) {
                            if (!fused_opacity_reg_loss_.is_valid()) {
                                fused_opacity_reg_loss_ = lfs::core::Tensor::zeros(
                                    {1}, lfs::core::Device::GPU);
                            }
                            fused_opacity_reg_loss_.zero_();
                            fused_extra_gradients.opacity_reg_loss = fused_opacity_reg_loss_;
                            fused_opacity_reg_loss_gpu = fused_opacity_reg_loss_;
                        }
                    } else {
                        // Freeze / non-backward FastGS iterations: keep legacy loss-only
                        // path so reported loss stays valid without a fused backward.
                        if (step_params.scale_reg_at(iter) > 0.0f) {
                            auto scale_loss_result =
                                lfs::training::losses::ScaleRegularization::forward_loss_only(
                                    model.scaling_raw(),
                                    {.weight = step_params.scale_reg_at(iter)});
                            if (!scale_loss_result) {
                                return lfs::from_legacy_expected<StepDisposition>(
                                           std::unexpected(scale_loss_result.error()),
                                           lfs::LegacyErrorContext{
                                               .code = lfs::ErrorCode::Internal,
                                               .domain = lfs::ErrorDomain::Training,
                                               .operation = "scale regularization forward (fastgs)",
                                               .source = LFS_SOURCE_SITE_CURRENT(),
                                           })
                                    .error();
                            }
                            fused_scale_reg_loss_gpu = *scale_loss_result;
                        }
                        if (step_params.opacity_reg > 0.0f) {
                            auto opacity_loss_result =
                                lfs::training::losses::OpacityRegularization::forward_loss_only(
                                    model.opacity_raw(),
                                    {.weight = step_params.opacity_reg});
                            if (!opacity_loss_result) {
                                return lfs::from_legacy_expected<StepDisposition>(
                                           std::unexpected(opacity_loss_result.error()),
                                           lfs::LegacyErrorContext{
                                               .code = lfs::ErrorCode::Internal,
                                               .domain = lfs::ErrorDomain::Training,
                                               .operation = "opacity regularization forward (fastgs)",
                                               .source = LFS_SOURCE_SITE_CURRENT(),
                                           })
                                    .error();
                            }
                            fused_opacity_reg_loss_gpu = *opacity_loss_result;
                        }
                    }
                }

                bool fastgs_elongation_fused_this_step = false;
                std::optional<lfs::gpu_ops::ShColorGradient> pending_shN_step;
                {
                    lfs::core::push_gpu_range("rasterize");
                    if (auto& model = strategy_->get_model(); model.has_frozen_ranges()) {
                        const std::unique_lock model_write_lock(model_access_mutex_);
                        if (noise_infill_step(model, params_.optimization, iter))
                            strategy_->restart_mean_lr();
                    }

                    lfs::core::Tensor gt_tile = gt_image;
                    lfs::core::Tensor bg_tile;
                    if (bg_image.is_valid() && !bg_image.is_empty()) {
                        bg_tile = bg_image;
                    }

                    // Render the tile
                    lfs::core::push_gpu_range("rasterize_forward");
                    PerfBenchCollector::phase_mark(PerfBenchCollector::PhaseBoundary::FwdBegin, iter);

                    // Storage for render output (used by both paths)
                    RenderOutput output;
                    bool gsplat_frame = false;
                    auto gsplat_mode = GsplatRenderMode::RGB;
                    FastRenderFrame fast_frame; // of a FastGS render only
                    // A FastGS render as a plain pinhole, the projection the pinhole-only priors below assume.
                    const auto fastgs_pinhole_render = [&] {
                        return fastgs_path && fast_frame.lens.kind == core::ProjectionKind::Pinhole;
                    };
                    // Camera-space rays [h, w, 3] of a FastGS render through a native lens, scaled to its depth
                    // (LensOps::rays); invalid for the other renders.
                    bool fastgs_lens_rays_ready = false;
                    const auto fastgs_lens_rays = [&]() -> lfs::core::Tensor {
                        const auto* const lens_ops = training_op_extensions(training_ops_->backend).lens;
                        if (!fastgs_path || fastgs_pinhole_render() || !lens_ops)
                            return {};
                        if (!fastgs_lens_rays_ready) {
                            const auto& tile = fast_frame.tile;
                            const lfs::core::TensorShape rays_shape{
                                static_cast<size_t>(tile.height), static_cast<size_t>(tile.width), 3};
                            if (!roi_camera_rays_.is_valid() || roi_camera_rays_.shape() != rays_shape)
                                roi_camera_rays_ = lfs::core::Tensor::empty(rays_shape, lfs::core::Device::GPU);
                            lens_ops->rays(native_render_lens_params(*cam, fast_frame.lens, tile), fast_frame.lens.domain_limit,
                                           tile.x, tile.y, roi_camera_rays_);
                            fastgs_lens_rays_ready = true;
                        }
                        return roi_camera_rays_;
                    };

                    // The camera's pixel grid at this render's resolution: a coarse stage renders fewer pixels
                    // than the camera's intrinsics describe.
                    const int render_full_width = coarse_active ? coarse_stage.width : cam->image_width();
                    const auto render_intrinsics = [&](const int tile_x, const int tile_y) {
                        const auto [fx, fy, cx, cy] = cam->get_intrinsics();
                        const float sx = coarse_active && cam->image_width() > 0
                                             ? static_cast<float>(coarse_stage.width) / static_cast<float>(cam->image_width())
                                             : 1.0f;
                        const float sy = coarse_active && cam->image_height() > 0
                                             ? static_cast<float>(coarse_stage.height) / static_cast<float>(cam->image_height())
                                             : 1.0f;
                        return kernels::DepthRayGrid{fx * sx, fy * sy,
                                                     cx * sx - static_cast<float>(tile_x),
                                                     cy * sy - static_cast<float>(tile_y)};
                    };
                    const auto render_ray_grid = [&](const int tile_x, const int tile_y) {
                        auto grid = depth_prior_ray_grid(*cam, tile_x, tile_y);
                        if (grid)
                            *grid = render_intrinsics(tile_x, tile_y);
                        return grid;
                    };

                    // A camera inside the crop box weights its pixels by the surface they show, which
                    // needs the rendered depth.
                    const bool roi_surface_weights = cropbox_ &&
                                                     params_.optimization.cropbox_loss_weight < 1.0f &&
                                                     cropbox_contains_camera(*cam);
                    const bool eligible_sfm_sky_vote =
                        !lidar_priors_active_ &&
                        (run_fastgs_gaussian_backward || run_gut_gaussian_backward) &&
                        !refining_this_step &&
                        iter >= schedule.sky_vote_start &&
                        iter < static_cast<int>(step_params.stop_refine) &&
                        sfm_seal_labels_valid &&
                        !in_popspa && !in_sparsification &&
                        skybox_ && !skybox_->is_closed_black() && !skybox_->is_sfm_enclosed() &&
                        skybox_->has_sky_prior() &&
                        (cam->is_undistort_prepared() ||
                         cam->camera_model_type() == lfs::core::CameraModelType::PINHOLE ||
                         renders_through_calibrated_lens(*cam));
                    {
                        LFS_VRAM_SCOPE("train.rasterize_forward");
                        LOG_VRAM_DIFF("train.rasterize_forward");
                        current_phase = StepPhase::Forward;
                        const bool normal_target_available =
                            lidar_priors_active_ || (normal_prior_usable_ && cam->has_normal());
                        const bool render_normal =
                            normal_supervision_started &&
                            ((step_params.normal_loss_weight > 0.0f && normal_target_available) ||
                             step_params.normal_consistency_weight > 0.0f);
                        const bool depth_loss_enabled =
                            step_params.use_depth_loss &&
                            (step_params.depth_loss_weight > 0.0f ||
                             (lidar_priors_active_ && step_params.lidar_depth_weight > 0.0f));
                        const bool lidar_depth_any_due =
                            !lidar_priors_active_ || lidar_prior_step_due(iter) || lidar_depth_anchor_due(iter);
                        if (step_params.gut) {
                            const MutationStamp forward_stamp{
                                static_cast<std::uint64_t>(iter), mutation_epoch_,
                                StepPhase::Forward, fastgs_strategy_hooks_at_start};
                            unsigned forward_attempts = 0;
                            if (render_normal)
                                gsplat_mode = GsplatRenderMode::RGB_D_N;
                            else if ((depth_loss_enabled && lidar_depth_any_due) || roi_surface_weights || eligible_sfm_sky_vote)
                                gsplat_mode = GsplatRenderMode::RGB_D;
                            for (;;) {
                                ++forward_attempts;
                                try {
                                    const auto result = gsplat_render(
                                        *training_ops_->gsplat, gsplat_saved_,
                                        *cam, strategy_->get_model(), bg,
                                        0, 0, 0, 0, 1.0f, step_params.mip_filter, gsplat_mode, bg_tile, output,
                                        cropbox_.has_value() && params_.optimization.cropbox_loss_weight < 1.0f,
                                        {.surface_depth = step_params.surface_consistent_depth,
                                         .render_width = coarse_active ? coarse_stage.width : 0,
                                         .render_height = coarse_active ? coarse_stage.height : 0,
                                         .temporal = temporal_sample ? &*temporal_sample : nullptr});
                                    if (result.code != lfs::gpu_ops::RasterResult::Code::Success) {
                                        lfs::core::pop_gpu_range();
                                        lfs::core::pop_gpu_range();
                                        return gsplat_raster_error(result);
                                    }
                                    gsplat_frame = true;
                                    break;
                                } catch (const lfs::Exception& exception) {
                                    const lfs::Error forward_error = exception.error();
                                    const RetryDecision decision = classify_forward_retry(
                                        forward_error, forward_stamp, forward_attempts);
                                    if (decision == RetryDecision::DoNotRetry) {
                                        lfs::core::pop_gpu_range(); // rasterize_forward
                                        lfs::core::pop_gpu_range(); // tile
                                        return forward_error;
                                    }
                                    LOG_ERROR(
                                        "GUT forward exhausted a resource (attempt {}): {}",
                                        forward_attempts, forward_error.detail());
                                    if (lfs::Status recovery = recover_from_oom(forward_error);
                                        !recovery) {
                                        lfs::core::pop_gpu_range(); // rasterize_forward
                                        lfs::core::pop_gpu_range(); // tile
                                        return std::move(recovery).error();
                                    }
                                }
                            }
                        } else {
                            const bool render_depth =
                                render_normal || roi_surface_weights || eligible_sfm_sky_vote ||
                                fused_extra_gradients.coherence.weight > 0.0f ||
                                (depth_loss_enabled && lidar_depth_any_due);
                            const MutationStamp forward_stamp{
                                static_cast<std::uint64_t>(iter), mutation_epoch_,
                                StepPhase::Forward, fastgs_strategy_hooks_at_start};
                            unsigned forward_attempts = 0;
                            bool fast_has_work = false;
                            for (;;) {
                                ++forward_attempts;
                                // The rasterizer replays a deferred frame that overflowed. Steps that would repeat more
                                // than their own gradients in a replay resolve the count in the forward instead. The
                                // calibration fit restarts its sums with the first tile and moves the field only after
                                // the count is known.
                                deferred_fast_count =
                                    may_replay_step && run_fastgs_gaussian_backward &&
                                    !refining_this_step && !morton_due && !in_sparsification &&
                                    !in_controller_phase && !in_popspa && !temporal_fastgs &&
                                    !lidar_priors_active_ && !eligible_sfm_sky_vote &&
                                    !schedule.in_void_seed_window(iter);
                                if (training_ops_->fast->set_deferred_count != nullptr)
                                    training_ops_->fast->set_deferred_count(fast_saved_, deferred_fast_count);
                                const auto raster_result = fast_render(
                                    *training_ops_->fast, fast_saved_, *cam, strategy_->get_model(), bg,
                                    0, 0, 0, 0, step_params.mip_filter, bg_tile, render_normal,
                                    render_depth, output, 1.0f, /*update_screen_share=*/true,
                                    {.surface_depth = step_params.surface_consistent_depth,
                                     .render_width = coarse_active ? coarse_stage.width : 0,
                                     .render_height = coarse_active ? coarse_stage.height : 0,
                                     .reserve_sky_nullspace = fused_extra_gradients.sky.weight > 0.0f,
                                     .reserve_edge_scores = fused_extra_gradients.edge_scores.is_valid(),
                                     .temporal = temporal_sample ? &*temporal_sample : nullptr,
                                     .frame = &fast_frame});
                                if (raster_result.code == lfs::gpu_ops::RasterResult::Code::Success) {
                                    fast_has_work = raster_result.has_work;
                                    break;
                                }

                                lfs::Error forward_error = fast_raster_error(raster_result);
                                // pathological 32-bit instance overflow must not
                                // kill the run — skip the step (loud error) and continue.
                                if (forward_error.code() == lfs::ErrorCode::FailedPrecondition &&
                                    forward_error.detail().find(
                                        "instance count exceeds 32-bit") != std::string::npos) {
                                    if (in_popspa || temporal_fastgs) {
                                        lfs::core::pop_gpu_range();
                                        lfs::core::pop_gpu_range();
                                        return std::move(forward_error);
                                    }
                                    LOG_ERROR(
                                        "Skipping iteration {} after FastGS instance overflow "
                                        "(bad frame, training continues): {}",
                                        iter,
                                        forward_error.detail());
                                    lfs::core::pop_gpu_range();
                                    lfs::core::pop_gpu_range();
                                    return iter < get_total_iterations() &&
                                                   !stop_requested_.load() &&
                                                   !stop_token.stop_requested()
                                               ? StepDisposition::Continue
                                               : StepDisposition::Stop;
                                }
                                const RetryDecision decision = classify_forward_retry(
                                    forward_error, forward_stamp, forward_attempts);
                                if (decision == RetryDecision::DoNotRetry) {
                                    lfs::core::pop_gpu_range();
                                    lfs::core::pop_gpu_range();
                                    return std::move(forward_error);
                                }

                                LOG_ERROR(
                                    "FastGS forward exhausted a resource (attempt {}): {}",
                                    forward_attempts, forward_error.detail());
                                if (lfs::Status recovery = recover_from_oom(forward_error);
                                    !recovery) {
                                    lfs::core::pop_gpu_range();
                                    lfs::core::pop_gpu_range();
                                    // recover_from_oom is the sole attachment point for
                                    // the initiating OOM; do not suppress it a second time.
                                    return std::move(recovery).error();
                                }
                            }

                            // POPSpa and temporal groups keep empty views in their optimizer schedule: the photometric
                            // backward of a POPSpa step is skipped, then shape, ADMM and Adam still commit it. A
                            // background-only view still belongs to the synchronized batch.
                            if (!fast_has_work && in_popspa) {
                                training_ops_->fast->release(fast_saved_);
                                popspa_empty_view = true;
                            } else if (!fast_has_work && !temporal_fastgs) {
                                training_ops_->fast->release(fast_saved_);
                                lfs::core::pop_gpu_range();
                                lfs::core::pop_gpu_range();
                                if (auto degenerate = check_invisible_iteration(iter))
                                    return std::move(*degenerate);
                                LOG_DEBUG("Skipping iteration {} - no visible primitives", iter);
                                return iter < get_total_iterations() && !stop_requested_.load() && !stop_token.stop_requested()
                                           ? StepDisposition::Continue
                                           : StepDisposition::Stop;
                            }
                        }
                    }

                    r_output = output; // Save last tile for densification
                    r_output.camera = cam;
                    r_output.target_image = gt_image;
                    r_output.stable_target_image = stable_gt;
                    lfs::core::pop_gpu_range();

                    // The loss scratch that is dead before the backward reuses the forward's sort space
                    // above the retained outputs; the backward rewinds over it.
                    const auto release_loss_scratch = [this] {
                        loss_step_scratch_ = {};
                        thin_structure_workspace_.step_scratch = {};
                        thin_structure_workspace_.step_scratch_bytes = 0;
                        if (training_ops_->photometric->bind_step_scratch)
                            training_ops_->photometric->bind_step_scratch(photo_saved_, {});
                    };
                    auto loss_scratch_guard = makeScopeGuard(release_loss_scratch);
                    // Starts the live frame's loss scratch over, for the photometric loss and its structure map.
                    const auto begin_loss_phase = [&] {
                        if (!training_ops_->photometric->bind_step_scratch)
                            return;
                        if (fastgs_path && !popspa_empty_view && training_ops_->fast->begin_loss_phase)
                            loss_step_scratch_ = training_ops_->fast->begin_loss_phase(fast_saved_);
                        else if (gsplat_frame && training_ops_->gsplat->begin_loss_phase)
                            loss_step_scratch_ = training_ops_->gsplat->begin_loss_phase(gsplat_saved_);
                        else
                            return;
                        training_ops_->photometric->bind_step_scratch(photo_saved_, loss_step_scratch_);
                    };
                    begin_loss_phase();

                    bool tile_context_cleaned = false;
                    auto cleanup_tile_context = [&]() {
                        if (tile_context_cleaned) {
                            return;
                        }
                        tile_context_cleaned = true;
                        release_loss_scratch();

                        if (gsplat_frame) {
                            training_ops_->gsplat->release(gsplat_saved_);
                            gsplat_frame = false;
                        } else if (fastgs_path) {
                            training_ops_->fast->release(fast_saved_);
                        }
                    };

                    FaceWeights face;
                    lfs::gpu_ops::AppearanceCoordinates coordinates;
                    if (view_lens) {
                        face = training_op_extensions(training_ops_->backend)
                                   .lens->face_weights(charts->second.lenses, face_index, charts->second.domain_area,
                                                       fast_frame.tile.x, fast_frame.tile.y,
                                                       output.image.shape()[2], output.image.shape()[1]);
                        face.retained_scale = charts->second.retained_scale;
                        if (const float share = charts->second.drawn_share(); share < 1.f)
                            face.measure.mul_(share);
                        coordinates = {.uv = face.uv, .periodic = face.periodic};
                    }
                    core::Tensor corrected_structure;
                    lfs::core::Tensor roi_weight;
                    auto prepare_target = [&](const core::Tensor& rendered, core::Tensor& mask, bool use_mask) {
                        const float gain = (fit || view_lens) ? std::max(step_params.thin_structure_weight, step_params.densify_structure_weight)
                                                              : step_params.thin_structure_weight;
                        const auto available_loss_scratch = [&]() -> size_t {
                            if (gsplat_frame)
                                return training_ops_->gsplat->loss_phase_available_bytes
                                           ? training_ops_->gsplat->loss_phase_available_bytes(gsplat_saved_)
                                           : 0;
                            return training_ops_->fast->loss_phase_available_bytes
                                       ? training_ops_->fast->loss_phase_available_bytes(fast_saved_)
                                       : 0;
                        };
                        const size_t ridge_scratch_bytes = loss_step_scratch_ ? available_loss_scratch() : 0;
                        const bool borrow_ridge_scratch = ridge_scratch_bytes > 0;
                        if (borrow_ridge_scratch) {
                            thin_structure_workspace_.step_scratch = loss_step_scratch_;
                            thin_structure_workspace_.step_scratch_bytes = ridge_scratch_bytes;
                        }
                        auto support = use_mask && step_params.mask_mode != core::param::MaskMode::AlphaConsistent ? mask : core::Tensor{};
                        if (view_lens && gain > 0.f) {
                            if (support.is_valid() && support.dtype() == core::DataType::UInt8 && step_params.mask_mode == core::param::MaskMode::SegmentAndIgnore)
                                support = support.gt(250.f);
                            support = support.is_valid() ? support.to(core::DataType::Float32) * roi_weight : roi_weight;
                        }
                        auto structure = get_thin_structure_map(cam->uid(), stable_gt, gain, support);
                        if (borrow_ridge_scratch) {
                            thin_structure_workspace_.step_scratch = {};
                            thin_structure_workspace_.step_scratch_bytes = 0;
                            // The ridge scratch is dead once `structure` is written, so the photometric loss
                            // reuses the same memory.
                            begin_loss_phase();
                        }
                        if (!fit) {
                            if (view_lens)
                                corrected_structure = structure;
                            return step_params.thin_structure_weight > 0.f ? structure : core::Tensor{};
                        }
                        const auto [fx, fy, cx, cy] = cam->get_intrinsics();
                        const auto lens = CalibrationCorrection::lens(cam->camera_model_type(), fx, fy,
                                                                      static_cast<int>(source_gt.shape()[2]),
                                                                      static_cast<int>(source_gt.shape()[1]));
                        const int x = 0, y = 0;
                        // A target composited over the training background is warped as foreground and alpha and
                        // composited afterwards, so a per-pixel background stays where the render has it.
                        const bool composited = stable_gt.data_ptr() != gt_image.data_ptr();
                        const CalibrationCorrection::Composite composite{
                            &pipelined_mask_, bg_image.is_valid() ? &bg_image : &bg, &background_, &stable_gt};
                        gt_tile = fit->warp(cam->photograph_uid(), lens.fx, lens.fy, x, y, composited ? source_gt : gt_image, rendered,
                                            mask, structure, edge_weight_map, tiles_processed == 0,
                                            composited ? &composite : nullptr, lens.wrap, view_lens);
                        corrected_structure = structure;
                        if (edge_weight_map.is_valid() && fused_extra_gradients.edge_scores.is_valid())
                            fused_extra_gradients.edge_weight_map = edge_weight_map;
                        r_output.target_image = gt_tile;
                        r_output.stable_target_image = composited ? stable_gt : gt_tile;
                        return step_params.thin_structure_weight > 0.f ? structure : core::Tensor{};
                    };

                    lfs::core::Tensor roi_report_weight;
                    // Whether the crop box weights follow the rendered surface, which makes them change every step.
                    bool roi_from_render = false;
                    if (strategy_)
                        install_cropbox_view_damping(strategy_->get_model(), gaussian_optimizer, *cam);
                    const bool roi_loss_weighting = cropbox_ && step_params.cropbox_loss_weight < 1.0f;
                    const bool roi_loss_report = cropbox_ && is_loss_readback_iteration(iter);
                    if (roi_loss_weighting || roi_loss_report) {
                        LFS_ASSERT_MSG(
                            output.width > 0 && output.height > 0,
                            "ROI loss weighting requires positive render dimensions");
                        const lfs::core::TensorShape roi_shape{
                            static_cast<size_t>(output.height),
                            static_cast<size_t>(output.width)};
                        const lfs::core::TensorExecutionTarget roi_stream = lfs::core::TensorExecutionTarget::current();
                        output.image.sync_to_stream(roi_stream);

                        cam->world_view_transform().sync_to_stream(roi_stream);
                        cam->cam_position().sync_to_stream(roi_stream);
                        const auto [raw_fx, raw_fy, raw_cx, raw_cy] = cam->get_intrinsics();
                        const float roi_sx =
                            (coarse_active && cam->image_width() > 0)
                                ? static_cast<float>(output.width) / static_cast<float>(cam->image_width())
                                : 1.0f;
                        const float roi_sy =
                            (coarse_active && cam->image_height() > 0)
                                ? static_cast<float>(output.height) / static_cast<float>(cam->image_height())
                                : 1.0f;
                        const float fx = raw_fx * roi_sx;
                        const float fy = raw_fy * roi_sy;
                        const float cx = raw_cx * roi_sx;
                        const float cy = raw_cy * roi_sy;
                        // Lens-distorted, fisheye and panoramic GUT cameras weight the pixels
                        // through their real rays; plain pinholes use the closed form.
                        const lfs::core::Tensor roi_rays =
                            gsplat_frame && gsplat_saved_.camera_rays.is_valid() &&
                                    gsplat_saved_.camera_rays.numel() == roi_shape.elements() * 3
                                ? gsplat_saved_.camera_rays
                                : fastgs_lens_rays();
                        const bool roi_surface = roi_surface_weights && output.depth.is_valid() &&
                                                 output.alpha.is_valid() &&
                                                 output.depth.numel() == roi_shape.elements() &&
                                                 output.alpha.numel() == roi_shape.elements();
                        roi_from_render = roi_surface;
                        lfs::core::Tensor roi_surface_depth, roi_surface_alpha;
                        if (roi_surface) {
                            roi_surface_depth = output.depth.contiguous();
                            roi_surface_alpha = output.alpha.contiguous();
                        }
                        const auto launch_roi_map = [&](const float outside_weight, lfs::core::Tensor& map) {
                            if (!map.is_valid() || map.shape() != roi_shape)
                                map = lfs::core::Tensor::empty(roi_shape, lfs::core::Device::GPU,
                                                               lfs::core::DataType::Float32);
                            if (map.execution_target() != roi_stream)
                                map.set_stream(roi_stream);
                            ops::RoiParams roi_params{
                                .image = {output.height, output.width},
                                .intrinsics = {fx, fy, cx, cy},
                                .minimum = {cropbox_->min.x, cropbox_->min.y, cropbox_->min.z},
                                .maximum = {cropbox_->max.x, cropbox_->max.y, cropbox_->max.z},
                                .outside_weight = outside_weight,
                                .inverse = cropbox_->inverse,
                            };
                            std::copy_n(&cropbox_->world_to_cropbox[0][0], 16, roi_params.world_to_cropbox.begin());
                            if (cropbox_->is_polygon()) {
                                roi_params.polygon = std::span(reinterpret_cast<const float*>(cropbox_->polygon.data()),
                                                               cropbox_->polygon.size() * 2);
                                roi_params.polygon_device = cropbox_polygon_device_;
                            }
                            training_ops_->training_image->roi(
                                cam->world_view_transform(), cam->cam_position(), roi_rays,
                                roi_surface_depth, roi_surface_alpha, map, roi_params);
                            map.sync_to_stream(lfs::core::TensorExecutionTarget::current());
                        };
                        if (roi_loss_weighting) {
                            launch_roi_map(step_params.cropbox_loss_weight, roi_weight_map_);
                            roi_weight = roi_weight_map_;
                            // Color variance weights its pixels like the photometric loss.
                            if (color_variance.weight > 0.0f)
                                color_variance.pixel_weight = roi_weight;
                        }
                        if (roi_loss_report) {
                            if (roi_loss_weighting && step_params.cropbox_loss_weight == 0.0f) {
                                roi_report_weight = roi_weight;
                            } else {
                                launch_roi_map(0.0f, roi_report_weight_map_);
                                roi_report_weight = roi_report_weight_map_;
                            }
                        }
                    }
                    if (const auto* wedges = corner_wedges_of(*cam, source_gt)) {
                        const auto outside_wedges = corner_wedge_weight(*wedges, fast_frame.tile.x, fast_frame.tile.y,
                                                                        output.width, output.height);
                        roi_weight = roi_weight.is_valid() ? roi_weight * outside_wedges : outside_wedges;
                        if (roi_report_weight.is_valid())
                            roi_report_weight = roi_report_weight * outside_wedges;
                        if (color_variance.weight > 0.0f)
                            color_variance.pixel_weight = roi_weight;
                    }

                    if (view_lens) {
                        roi_weight = roi_weight.is_valid() ? roi_weight * face.validity : face.validity;
                        if (color_variance.weight > 0)
                            color_variance.pixel_weight = roi_weight * face.measure;
                    }
                    // Pixels without a ray in the native lens domain take no loss and no depth gradient, nor count in
                    // the reported ROI loss; the photograph still holds content there, which splats reaching them
                    // could only fit through the fold.
                    auto native_validity =
                        fastgs_path ? native_render_validity(*cam, fast_frame.lens, fast_frame.tile, core::DataType::UInt8)
                                    : lfs::core::Tensor{};
                    const bool use_mask = step_params.mask_mode != core::param::MaskMode::None &&
                                          (cam->has_mask() || (step_params.use_alpha_as_mask && cam->has_alpha()));
                    if (native_validity.is_valid()) {
                        // SSIM, clipping, structure and residual kernels consume 0/1 bytes directly.
                        if (use_mask || roi_weight.is_valid() || roi_report_weight.is_valid() ||
                            color_variance.weight > 0.f)
                            native_validity = native_validity.to(core::DataType::Float32);
                        roi_weight = roi_weight.is_valid() ? roi_weight * native_validity : native_validity;
                        if (roi_report_weight.is_valid())
                            roi_report_weight = roi_report_weight * native_validity;
                        if (color_variance.weight > 0.0f)
                            color_variance.pixel_weight = roi_weight;
                    }
                    const auto float_roi = [&]() -> const core::Tensor& {
                        if (roi_weight.is_valid() && roi_weight.dtype() != core::DataType::Float32)
                            roi_weight = roi_weight.to(core::DataType::Float32);
                        return roi_weight;
                    };
                    // Exclude pixels that warp outside the photograph from all downstream mask,
                    // neighborhood (SSIM, gradient residual, Haar, contrast-deficit), normal, and
                    // ray-routing supervision without mutating shared ROI workspace buffers.
                    const auto apply_warp_validity = [&]() {
                        if (!fit)
                            return;
                        auto warp_validity = fit->validity();
                        if (!warp_validity.is_valid())
                            return;
                        if (use_mask || roi_weight.is_valid() || roi_report_weight.is_valid() ||
                            color_variance.weight > 0.f) {
                            warp_validity = warp_validity.to(core::DataType::Float32);
                            if (roi_weight.is_valid() && roi_weight.dtype() != core::DataType::Float32)
                                roi_weight = roi_weight.to(core::DataType::Float32);
                        }
                        roi_weight = roi_weight.is_valid() ? roi_weight * warp_validity : warp_validity;
                        if (roi_report_weight.is_valid())
                            roi_report_weight = roi_report_weight * warp_validity;
                        if (color_variance.weight > 0.0f)
                            color_variance.pixel_weight = view_lens ? roi_weight * face.measure : roi_weight;
                    };
                    current_phase = StepPhase::Loss;
                    if (in_controller_phase) {
                        // Controller phase: forward through ISP with controller params, photometric loss,
                        // backward only through controller (base params frozen)
                        lfs::core::push_gpu_range("controller_phase");
                        LFS_VRAM_SCOPE("train.controller_phase");
                        LOG_VRAM_DIFF("train.controller_phase");
                        auto tile_context_guard = makeScopeGuard(cleanup_tile_context);

                        // The predict() below fills shared pool buffers (and pred aliases one)
                        // that backward() consumes; hold the transaction lock so a concurrent
                        // viewport/export prediction cannot corrupt the pair.
                        std::lock_guard<std::mutex> controller_lock(ppisp_controller_pool_->predict_mutex());

                        const bool ctrl_grid_on = bilateral_grid_ && step_params.bilateral_grid_active();
                        lfs::core::Tensor ppisp_input = output.image;
                        if (ctrl_grid_on) {
                            LFS_VRAM_SCOPE("train.bilateral_grid.forward");
                            LOG_VRAM_DIFF("train.bilateral_grid.forward");
                            ppisp_input = bilateral_grid_->apply(output.image, cam->photograph_uid(), coordinates);
                        }

                        lfs::core::Tensor pred;
                        lfs::core::Tensor corrected_image;
                        {
                            LFS_VRAM_SCOPE("train.ppisp_controller.forward");
                            LOG_VRAM_DIFF("train.ppisp_controller.forward");
                            pred = ppisp_controller_pool_->predict(ppisp_cam_idx, ppisp_input.unsqueeze(0), 1.0f);
                            corrected_image = ppisp_->apply_with_controller_params(
                                ppisp_input, pred, ppisp_cam_idx, {}, lfs::core::DataType::Float16);
                        }
                        if (ctrl_grid_on) {
                            ppisp_input = {};
                        }
                        const lfs::core::Tensor raw_loss_input = output.image;

                        // Photometric loss
                        lfs::core::push_gpu_range("compute_photometric_loss");
                        PerfBenchCollector::phase_mark(PerfBenchCollector::PhaseBoundary::LossBegin, iter);
                        lfs::core::Tensor tile_loss;
                        lfs::core::Tensor tile_grad;
                        lfs::core::Tensor tile_mask_regularization_loss;

                        {
                            LFS_VRAM_SCOPE("train.photometric_loss");
                            LOG_VRAM_DIFF("train.photometric_loss");
                            auto mask = use_mask ? step_mask() : lfs::core::Tensor{};
                            const auto structure_map = prepare_target(corrected_image, mask, use_mask);
                            apply_warp_validity();
                            if (use_mask || roi_weight.is_valid() || structure_map.is_valid()) {

                                lfs::core::Tensor mask_tile = mask;

                                auto result = compute_photometric_loss_with_mask(
                                    corrected_image, gt_tile, mask_tile, roi_weight, output.alpha,
                                    step_params, raw_loss_input, structure_map, iter, roi_from_render ? nullptr : cam,
                                    learning_fit, face, lfs::gpu_ops::PhotoMaps::None);
                                if (!result) {
                                    lfs::core::pop_gpu_range();
                                    lfs::core::pop_gpu_range();
                                    lfs::core::pop_gpu_range();
                                    return lfs::from_legacy_expected<StepDisposition>(
                                               std::unexpected(result.error()),
                                               lfs::LegacyErrorContext{
                                                   .code = lfs::ErrorCode::Internal,
                                                   .domain = lfs::ErrorDomain::Training,
                                                   .operation = "photometric loss with mask (controller phase)",
                                                   .source = LFS_SOURCE_SITE_CURRENT(),
                                               })
                                        .error();
                                }
                                tile_loss = result->loss;
                                tile_grad = result->grad_corrected;
                                tile_mask_regularization_loss = result->mask_regularization_loss;
                            } else {
                                auto result = compute_photometric_loss_with_gradient(
                                    corrected_image, gt_tile, step_params, raw_loss_input, iter, learning_fit,
                                    lfs::gpu_ops::PhotoMaps::None);
                                if (!result) {
                                    lfs::core::pop_gpu_range();
                                    lfs::core::pop_gpu_range();
                                    lfs::core::pop_gpu_range();
                                    return lfs::from_legacy_expected<StepDisposition>(
                                               std::unexpected(result.error()),
                                               lfs::LegacyErrorContext{
                                                   .code = lfs::ErrorCode::Internal,
                                                   .domain = lfs::ErrorDomain::Training,
                                                   .operation = "photometric loss with gradient (controller phase)",
                                                   .source = LFS_SOURCE_SITE_CURRENT(),
                                               })
                                        .error();
                                }
                                tile_loss = result->loss;
                                tile_grad = result->grad_corrected;
                            }
                            if (roi_report_weight.is_valid()) {
                                region_image_loss = report_region_image_loss(
                                    corrected_image, raw_loss_input, gt_tile, mask, roi_report_weight, structure_map,
                                    step_params, iter, tile_mask_regularization_loss, roi_from_render ? nullptr : cam);
                                reported_image_loss = tile_loss;
                            }
                        }

                        loss_tensor_gpu = loss_tensor_gpu + tile_loss;
                        tiles_processed++;
                        lfs::core::pop_gpu_range(); // compute_photometric_loss
                        if (live_vram_profiler_enabled()) {
                            record_vram_tensor("train.losses", "controller.tile_loss", tile_loss);
                            record_vram_tensor("train.losses", "controller.tile_grad", tile_grad);
                            record_vram_tensor("train.appearance", "ppisp_controller.prediction", pred);
                            {
                                const auto loss_ws =
                                    training_ops_->photometric->workspace_bytes(photo_saved_);
                                record_vram_current("train.losses", "loss_workspace_arena",
                                                    loss_ws.allocated);
                                auto& profiler = lfs::diagnostics::VramProfiler::instance();
                                profiler.setGauge("vram.audit.loss_workspace.required_bytes",
                                                  static_cast<double>(loss_ws.required));
                                profiler.setGauge("vram.audit.loss_workspace.allocated_bytes",
                                                  static_cast<double>(loss_ws.allocated));
                                if (PerfBenchCollector::enabled()) {
                                    PerfBenchCollector::instance().set_loss_workspace_bytes(
                                        loss_ws.required, loss_ws.allocated);
                                }
                            }
                        }

                        if (fit)
                            fit->clear_outside(tile_grad);
                        corrected_image = {};

                        // ISP backward for controller params
                        {
                            LFS_VRAM_SCOPE("train.ppisp_controller.backward");
                            LOG_VRAM_DIFF("train.ppisp_controller.backward");
                            if (ctrl_grid_on) {
                                ppisp_input = bilateral_grid_->apply(output.image, cam->photograph_uid(), coordinates);
                            }
                            auto ctrl_grad = ppisp_->backward_with_controller_params(ppisp_input, tile_grad, pred, ppisp_cam_idx);
                            ppisp_controller_pool_->backward(ppisp_cam_idx, ctrl_grad);
                        }
                        if (training_ops_->photometric->add_raw_gradient != nullptr) {
                            lfs::core::Tensor no_raster_grad;
                            training_ops_->photometric->add_raw_gradient(photo_saved_, no_raster_grad);
                        }

                        lfs::core::pop_gpu_range(); // controller_phase
                    } else {
                        // Normal phase: full forward + backward through all components
                        auto tile_context_guard = makeScopeGuard(cleanup_tile_context);

                        const auto& opt = step_params;
                        const bool exposure_correction = opt.use_exposure_correction;
                        const bool use_censored_clipping = exposure_correction;
                        const bool grid_on = bilateral_grid_ && opt.bilateral_grid_active();
                        const bool ppisp_on = ppisp_ && opt.ppisp_active();
                        const int ppisp_uid = ppisp_on ? ppisp_frame_uid(*cam) : cam->uid();
                        auto mask_tile = use_mask ? step_mask() : lfs::core::Tensor{};
                        const bool grid_active_this_iter =
                            grid_on &&
                            (!exposure_correction ||
                             iter >= opt.exposure_correction_grid_start_iter);

                        // Depth-aware unoccluded multi-view sky-floater voting (LiDAR path).
                        if (lidar_priors_active_ &&
                            (run_fastgs_gaussian_backward || run_gut_gaussian_backward) &&
                            !refining_this_step && iter >= 3000 && !in_popspa && !in_sparsification &&
                            skybox_ && !skybox_->is_closed_black() &&
                            (lidar_solid_labels_valid || (sfm_seal_labels_valid && (iter % 2 == 0)))) {
                            auto& vote_model = strategy_->get_model();
                            const auto& vote_depth =
                                lidar_solid_labels_valid ? lidar_seal_depth_buffer_ : sfm_seal_depth_buffer_;
                            const auto& vote_fg =
                                lidar_solid_labels_valid ? lidar_fg_bwd_mask_ : sfm_fg_bwd_mask_;
                            const size_t n_splats = static_cast<size_t>(vote_model.size());
                            if (n_splats > 0 && vote_depth.is_valid() && vote_fg.is_valid()) {
                                auto& votes = skybox_->prepare_sky_votes(n_splats);
                                const bool has_shell = lidar_priors_ && lidar_priors_->has_support_shell();
                                const auto zone_flags = has_shell ? lidar_priors_->masks().zone_flags : lfs::core::Tensor{};
                                const auto core_mask = has_shell ? lidar_priors_->masks().core : lfs::core::Tensor{};
                                const float vote_min_cap_r = has_shell ? 0.0f : (2.0f * sky_capture_radius_);
                                skybox_->accumulate_sky_floater_votes(
                                    vote_model.means(), vote_model.opacity_raw(), zone_flags, core_mask, *cam, vote_depth, vote_fg,
                                    output.alpha, output.depth,
                                    sky_capture_center_, vote_min_cap_r, votes.vis, votes.sky, votes.fg);
                                ++votes.views;
                            }
                        }

                        // Empty sealed-foreground void seeding (e.g., featureless white valley cloud sea,
                        // blank walls, smooth water, or dark parapet-shadowed floors with zero initial points).
                        // Collects interior void seeds during milestone windows and injects them on the next
                        // exclusive refine boundary by recycling dead low-opacity slots (zero cap growth).
                        const bool in_void_seed_window =
                            schedule.in_void_seed_window(iter) && iter % (lidar_solid_labels_valid ? 12 : 8) == 0;
                        if (in_void_seed_window && !step_params.geometry_frozen() &&
                            pending_void_log_scales_.size() < 512 && !in_popspa &&
                            !in_sparsification && fastgs_path &&
                            (sfm_seal_labels_valid || lidar_solid_labels_valid) &&
                            output.alpha.is_valid() && output.depth.is_valid() &&
                            output.alpha.numel() == output.depth.numel()) {
                            const auto& seal_mask_t =
                                lidar_solid_labels_valid ? lidar_solid_only_mask_ : sfm_fg_seal_mask_;
                            const int vw = output.width;
                            const int vh = output.height;
                            const bool gt_ok =
                                gt_image.is_valid() &&
                                (gt_image.dtype() == lfs::core::DataType::Float32 ||
                                 gt_image.dtype() == lfs::core::DataType::UInt8) &&
                                gt_image.numel() == static_cast<size_t>(3 * vw * vh);
                            if (seal_mask_t.is_valid() && seal_mask_t.numel() == static_cast<size_t>(vw * vh) &&
                                gt_ok && vw >= 64 && vh >= 64) {
                                constexpr int kPitch = 16;
                                const bool mask_is_seg_ignore =
                                    step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore;
                                const lfs::core::Tensor active_mask =
                                    (use_mask && mask_tile.is_valid() &&
                                     mask_tile.numel() == static_cast<size_t>(vw * vh))
                                        ? mask_tile
                                        : lfs::core::Tensor();
                                const lfs::core::Tensor active_roi =
                                    (roi_weight.is_valid() && roi_weight.numel() == static_cast<size_t>(vw * vh))
                                        ? roi_weight
                                        : lfs::core::Tensor();
                                const auto void_cells = kernels::blob_seeding::collect_void_seed_cells(
                                    seal_mask_t, output.alpha, active_mask, active_roi,
                                    {.width = vw,
                                     .height = vh,
                                     .pitch = kPitch,
                                     .mask_is_seg_ignore = mask_is_seg_ignore,
                                     .mask_keep_min = kernels::kMaskKeepMin,
                                     .min_cells = 8});
                                if (void_cells.size() >= 8) {
                                    const auto alpha_cpu = output.alpha.cpu().contiguous();
                                    const float* ap = alpha_cpu.ptr<float>();
                                    const auto depth_cpu = output.depth.cpu().contiguous();
                                    const auto gt_cpu = gt_image.cpu().contiguous();
                                    lfs::core::Tensor lidar_sd_cpu;
                                    const float* lidar_sdp = nullptr;
                                    if (lidar_solid_labels_valid && lidar_solid_depth_buffer_.is_valid() &&
                                        lidar_solid_depth_buffer_.numel() == static_cast<size_t>(vw * vh)) {
                                        lidar_sd_cpu = lidar_solid_depth_buffer_.cpu().contiguous();
                                        lidar_sdp = lidar_sd_cpu.ptr<float>();
                                    }
                                    const float* dp = depth_cpu.ptr<float>();
                                    const bool gt_is_u8 = (gt_cpu.dtype() == lfs::core::DataType::UInt8);
                                    const float* gp_f32 = gt_is_u8 ? nullptr : gt_cpu.ptr<float>();
                                    const uint8_t* gp_u8 = gt_is_u8 ? gt_cpu.ptr<uint8_t>() : nullptr;
                                    const auto [fx, fy, cx, cy] = cam->get_intrinsics();
                                    assert(vw == cam->image_width() && vh == cam->image_height());
                                    const auto& void_lens = fast_frame.lens;
                                    const bool void_native_lens =
                                        void_lens.kind != core::ProjectionKind::Pinhole;
                                    const bool void_fisheye =
                                        void_lens.kind == core::ProjectionKind::Fisheye;
                                    const auto* const lens_ops = training_op_extensions(training_ops_->backend).lens;
                                    const core::UndistortParams void_lens_params =
                                        void_native_lens ? native_lens_params(*cam, void_lens) : core::UndistortParams{};
                                    const bool solid_depth_along_ray =
                                        cam->is_undistort_prepared() &&
                                        lfs::core::keeps_ray_distance(cam->undistort_params());
                                    const auto W2C_cpu = cam->world_view_transform().cpu().contiguous();
                                    const auto C_cpu = cam->cam_position().cpu().contiguous();
                                    const float* W2C = W2C_cpu.ptr<float>();
                                    const float* Cc = C_cpu.ptr<float>();
                                    const size_t n_pix = static_cast<size_t>(vw) * static_cast<size_t>(vh);
                                    constexpr int kDirs[8][2] = {
                                        {1, 0},
                                        {-1, 0},
                                        {0, 1},
                                        {0, -1},
                                        {1, 1},
                                        {1, -1},
                                        {-1, 1},
                                        {-1, -1}};
                                    const size_t stride_c = std::max<size_t>(1, void_cells.size() / 64);
                                    const float min_reseed_sky_dist = sky_reseed_min_distance(
                                        params_.optimization.use_lidar_priors, sky_capture_radius_);
                                    size_t added_view = 0;
                                    for (size_t ci = 0;
                                         ci < void_cells.size() && added_view < 64 &&
                                         pending_void_log_scales_.size() < 512;
                                         ci += stride_c) {
                                        const int x = void_cells[ci].first;
                                        const int y = void_cells[ci].second;
                                        const size_t pidx = static_cast<size_t>(y) * vw + x;
                                        float rx = (static_cast<float>(x) + 0.5f - cx) / fx;
                                        float ry = (static_cast<float>(y) + 0.5f - cy) / fy;
                                        float rz = 1.0f;
                                        if (void_native_lens) {
                                            std::array<float, 3> ray_dir{};
                                            if (!lens_ops ||
                                                !lens_ops->unproject(void_lens_params, void_lens.domain_limit,
                                                                     static_cast<float>(x) + 0.5f,
                                                                     static_cast<float>(y) + 0.5f, ray_dir))
                                                continue;
                                            if (void_fisheye) {
                                                // Native fisheye depths (both LiDAR solid and FastGS render) are
                                                // radial distances ||p_cam|| along the unit ray.
                                                rx = ray_dir[0];
                                                ry = ray_dir[1];
                                                rz = ray_dir[2];
                                            } else {
                                                if (!(ray_dir[2] > 1e-4f))
                                                    continue;
                                                rx = ray_dir[0] / ray_dir[2];
                                                ry = ray_dir[1] / ray_dir[2];
                                                rz = 1.0f;
                                            }
                                        }
                                        float d_seed = 0.0f;
                                        bool has_verified_lidar_depth = false;
                                        if (lidar_sdp != nullptr) {
                                            const float sd = lidar_sdp[pidx];
                                            if (std::isfinite(sd) && sd > 0.25f && sd < 20000.0f) {
                                                d_seed = (!void_native_lens && solid_depth_along_ray)
                                                             ? sd / std::sqrt(rx * rx + ry * ry + 1.0f)
                                                             : sd;
                                                has_verified_lidar_depth = true;
                                            }
                                        }
                                        if (d_seed <= 0.0f) {
                                            std::vector<float> hit_depths;
                                            hit_depths.reserve(8);
                                            for (int di = 0; di < 8; ++di) {
                                                for (int step = 8; step <= 288; step += 8) {
                                                    const int nx = x + kDirs[di][0] * step;
                                                    const int ny = y + kDirs[di][1] * step;
                                                    if (nx < 0 || nx >= vw || ny < 0 || ny >= vh)
                                                        break;
                                                    const size_t nidx = static_cast<size_t>(ny) * vw + nx;
                                                    const float na = ap[nidx];
                                                    if (na > 0.50f) {
                                                        const float nd = dp[nidx] / na;
                                                        if (std::isfinite(nd) && nd > 0.5f && nd < 20000.0f)
                                                            hit_depths.push_back(nd);
                                                        break;
                                                    }
                                                }
                                            }
                                            if (hit_depths.size() < 3)
                                                continue;
                                            std::sort(hit_depths.begin(), hit_depths.end());
                                            const float d_min = hit_depths.front();
                                            const float d_max = hit_depths.back();
                                            d_seed = hit_depths[hit_depths.size() / 2];
                                            if (!lidar_solid_labels_valid && 0.90f * d_max >= 2.0f * d_min) {
                                                // SfM layered void (e.g. valley fog between close grass and far mountains):
                                                // place far-biased behind foreground so it never occludes foreground surfaces.
                                                const size_t p80 = std::min(hit_depths.size() - 1, (hit_depths.size() * 4) / 5);
                                                const float d_hi = hit_depths[p80];
                                                const float d_lo = hit_depths[hit_depths.size() / 2];
                                                d_seed = std::exp(0.5f * (std::log(d_lo) + std::log(d_hi)));
                                                d_seed = std::clamp(d_seed, 2.0f * d_min, 0.90f * d_max);
                                            }
                                        }
                                        const float wx = W2C[0] * rx + W2C[4] * ry + W2C[8] * rz;
                                        const float wy = W2C[1] * rx + W2C[5] * ry + W2C[9] * rz;
                                        const float wz = W2C[2] * rx + W2C[6] * ry + W2C[10] * rz;
                                        const std::array<float, 3> pos{
                                            Cc[0] + d_seed * wx,
                                            Cc[1] + d_seed * wy,
                                            Cc[2] + d_seed * wz};
                                        const auto read_gt = [&](const size_t ch) -> float {
                                            const size_t off = ch * n_pix + pidx;
                                            return gt_is_u8
                                                       ? (static_cast<float>(gp_u8[off]) * (1.0f / 255.0f))
                                                       : std::clamp(gp_f32[off], 0.0f, 1.0f);
                                        };
                                        const std::array<float, 3> rgb{read_gt(0), read_gt(1), read_gt(2)};
                                        const std::array<float, 3> camera_center{Cc[0], Cc[1], Cc[2]};
                                        // Sealed holes and inferred foreground carry LiDAR labels without a measured
                                        // depth; only a measured depth vouches for the seed against the sky prior.
                                        if (!has_verified_lidar_depth && skybox_ && skybox_->has_sky_prior() &&
                                            skybox_->is_sky_prior_point(
                                                pos.data(), rgb.data(), camera_center, min_reseed_sky_dist,
                                                /*require_prior_agreement=*/true)) {
                                            continue;
                                        }
                                        pending_void_means_.insert(pending_void_means_.end(), pos.begin(), pos.end());
                                        pending_void_colors_.insert(pending_void_colors_.end(), rgb.begin(), rgb.end());
                                        const float max_s = lidar_solid_labels_valid ? 0.12f : 200.0f;
                                        const float world_scale =
                                            std::clamp(0.65f * static_cast<float>(kPitch) * d_seed / fx, 0.02f, max_s);
                                        pending_void_log_scales_.push_back(std::log(world_scale));
                                        ++added_view;
                                    }
                                }
                            }
                        }

                        lfs::gpu_ops::AppearanceGate appearance_gate;
                        if (skybox_mask && !has_external_skybox_mask &&
                            output.image.is_valid() && output.image.ndim() == 3) {
                            appearance_gate = seal_appearance_gate(
                                skybox_mask->mask, output.alpha, cam->image_width(), cam->image_height(),
                                fast_frame.tile.x, fast_frame.tile.y,
                                static_cast<int>(output.image.shape()[2]), static_cast<int>(output.image.shape()[1]));
                        }
                        lfs::core::Tensor corrected_image = output.image;
                        // Until a correction writes a new image, corrected_image is the raw render,
                        // which the color variance backward still reads: clamp a copy of it then.
                        const auto clamp_corrected = [&]() {
                            if (corrected_image.dtype() != lfs::core::DataType::Float32)
                                return;
                            if (color_variance.weight > 0.0f &&
                                corrected_image.data_ptr() == output.image.data_ptr())
                                corrected_image = corrected_image.clamp(0.0f, 1.0f);
                            else
                                corrected_image.clamp_(0.0f, 1.0f);
                        };
                        if (exposure_correction) {
                            if (ppisp_on && lidar_priors_active_ && !ppisp_frozen) {
                                ppisp_->warm_start_exposure_from_render(
                                    ppisp_uid, output.image, gt_tile, output.alpha, mask_tile, float_roi(),
                                    opt.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore,
                                    appearance_gate);
                            }
                            if (ppisp_on && grid_active_this_iter) {
                                lfs::core::push_gpu_range("ppisp_bilateral_grid_forward");
                                LFS_VRAM_SCOPE("train.bilateral_grid.forward");
                                LOG_VRAM_DIFF("train.bilateral_grid.forward");
                                corrected_image = lfs::core::Tensor::empty(
                                    output.image.shape(), lfs::core::Device::GPU, lfs::core::DataType::Float16);
                                bilateral_grid_->apply_after_ppisp(
                                    output.image, corrected_image, ppisp_->frame_parameters(cam->camera_id(), ppisp_uid),
                                    cam->photograph_uid(), coordinates, /*clamp_01=*/true);
                                lfs::core::pop_gpu_range();
                            } else if (ppisp_on) {
                                lfs::core::push_gpu_range("ppisp_forward");
                                LFS_VRAM_SCOPE("train.ppisp.forward");
                                LOG_VRAM_DIFF("train.ppisp.forward");
                                corrected_image = ppisp_->apply(
                                    output.image, cam->camera_id(), ppisp_uid, {},
                                    lfs::core::DataType::Float16, /*clamp_01=*/true);
                                lfs::core::pop_gpu_range();
                            } else if (grid_active_this_iter) {
                                lfs::core::push_gpu_range("bilateral_grid_forward");
                                LFS_VRAM_SCOPE("train.bilateral_grid.forward");
                                LOG_VRAM_DIFF("train.bilateral_grid.forward");
                                corrected_image = bilateral_grid_->apply(
                                    output.image, cam->photograph_uid(), coordinates,
                                    lfs::core::DataType::Float16, /*clamp_01=*/true);
                                lfs::core::pop_gpu_range();
                            } else {
                                clamp_corrected();
                            }
                        } else {
                            if (grid_on) {
                                lfs::core::push_gpu_range("bilateral_grid_forward");
                                LFS_VRAM_SCOPE("train.bilateral_grid.forward");
                                LOG_VRAM_DIFF("train.bilateral_grid.forward");
                                corrected_image = bilateral_grid_->apply(
                                    output.image, cam->photograph_uid(), coordinates,
                                    lfs::core::DataType::Float16, /*clamp_01=*/!ppisp_on);
                                lfs::core::pop_gpu_range();
                            }

                            if (ppisp_on) {
                                lfs::core::push_gpu_range("ppisp_forward");
                                LFS_VRAM_SCOPE("train.ppisp.forward");
                                LOG_VRAM_DIFF("train.ppisp.forward");
                                // Replay the FP16 bilateral-grid output in backward instead of keeping a second
                                // full-resolution appearance image live through the photometric loss.
                                if (grid_on) {
                                    ppisp_->apply_in_place(corrected_image, cam->camera_id(), ppisp_uid);
                                } else {
                                    corrected_image = ppisp_->apply(
                                        output.image, cam->camera_id(), ppisp_uid, {},
                                        lfs::core::DataType::Float16);
                                }
                                lfs::core::pop_gpu_range();
                            }
                            // Final tonemapping: clamp to [0, 1] for loss computation.
                            // skip when PPISP or bilateral grid already clamped.
                            if (!ppisp_on && !grid_on) {
                                clamp_corrected();
                            }
                        }
                        // For decoupled D-SSIM, the active appearance model provides the corrected image
                        // for the L1/luminance terms, while contrast/structure still use the raw render
                        // (pinning bare-PLY exposure to 1.0x without keeping an extra PPISP buffer live).
                        const lfs::core::Tensor raw_loss_input =
                            (grid_on || ppisp_on) ? output.image : lfs::core::Tensor{};

                        // Occlusion-culled multi-view free-space sky vs verified-surface evidence (SfM path).
                        // Runs after appearance correction so pre-PPISP output.image checks skysphere dominance
                        // exposure-invariantly while post-PPISP corrected_image verifies physical surface fit.
                        if (eligible_sfm_sky_vote) {
                            auto& vote_model = strategy_->get_model();
                            const size_t n_splats = static_cast<size_t>(vote_model.size());
                            if (n_splats > 0 && sfm_seal_depth_buffer_.is_valid() && sfm_fg_bwd_mask_.is_valid() &&
                                stable_gt.is_valid() && output.image.is_valid() && corrected_image.is_valid()) {
                                auto& votes = skybox_->prepare_sky_votes(n_splats);
                                lfs::core::Tensor vote_valid_mask;
                                if (use_mask && mask_tile.is_valid() && mask_tile.numel() > 0 &&
                                    (step_params.mask_mode == lfs::core::param::MaskMode::Ignore ||
                                     step_params.mask_mode == lfs::core::param::MaskMode::Segment ||
                                     step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore)) {
                                    lfs::core::Tensor m = mask_tile;
                                    if (m.ndim() == 3 && m.shape()[0] == 1)
                                        m = m.squeeze(0);
                                    if (m.ndim() == 2 && m.shape()[0] == stable_gt.shape()[1] &&
                                        m.shape()[1] == stable_gt.shape()[2]) {
                                        if (m.device() != lfs::core::Device::GPU)
                                            m = m.gpu();
                                        if (step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore) {
                                            const float keep_min =
                                                (m.dtype() == lfs::core::DataType::UInt8 ||
                                                 m.dtype() == lfs::core::DataType::Bool)
                                                    ? 250.0f
                                                    : lfs::training::kernels::kMaskKeepMin;
                                            vote_valid_mask =
                                                m.gt(keep_min).to(lfs::core::DataType::Float32).contiguous();
                                        } else if (m.dtype() == lfs::core::DataType::UInt8 ||
                                                   m.dtype() == lfs::core::DataType::Bool) {
                                            vote_valid_mask =
                                                m.gt(0.0f).to(lfs::core::DataType::Float32).contiguous();
                                        } else {
                                            vote_valid_mask =
                                                m.ge(0.5f).to(lfs::core::DataType::Float32).contiguous();
                                        }
                                    }
                                }
                                if (skybox_->accumulate_sfm_sky_evidence(
                                        vote_model.means(), vote_model.opacity_raw(), *cam, output.image,
                                        corrected_image, stable_gt, sfm_seal_depth_buffer_, vote_valid_mask,
                                        output.alpha, output.depth, votes.vis, votes.sky, votes.fg,
                                        sfm_fg_bwd_mask_)) {
                                    ++votes.views;
                                }
                            }
                        }

                        lfs::core::push_gpu_range("compute_photometric_loss");
                        PerfBenchCollector::phase_mark(PerfBenchCollector::PhaseBoundary::LossBegin, iter);
                        lfs::core::Tensor tile_loss;
                        lfs::core::Tensor tile_grad;
                        lfs::core::Tensor tile_mask_regularization_loss;
                        lfs::core::Tensor tile_grad_raw;
                        std::optional<RawGradientResidual> tile_raw_residual;
                        lfs::core::Tensor tile_grad_alpha;
                        lfs::core::Tensor tile_grad_depth;
                        lfs::core::Tensor tile_grad_normal;
                        lfs::core::Tensor tile_error_map;
                        // Retain the photometric workspace view through all normal and neighborhood terms.
                        lfs::core::Tensor normal_terms_weight;
                        lfs::core::Tensor photometric_terms_weight;
                        bool depth_grad_buffers_active = false;
                        lfs::core::Tensor active_depth_loss_grad;
                        lfs::core::Tensor active_depth_loss_grad_alpha;
                        lfs::core::Tensor active_normal_loss_grad;
                        lfs::core::Tensor active_fused_depth;
                        lfs::core::Tensor active_fused_depth_weight;
                        lfs::core::Tensor active_fused_normal;
                        lfs::core::Tensor active_fused_normal_weight;
                        const bool lidar_mono_fusion_possible =
                            (pipelined_depth_.is_valid() && pipelined_depth_.numel() > 0) || cam->has_depth() ||
                            (normal_prior_usable_ &&
                             ((pipelined_normal_.is_valid() && pipelined_normal_.numel() > 0) || cam->has_normal()));
                        const auto roi_weight_on_stream =
                            [&](const lfs::core::TensorExecutionTarget stream) -> const lfs::core::Tensor& {
                            if (!roi_weight.is_valid()) {
                                return roi_weight;
                            }
                            float_roi().sync_to_stream(stream);
                            return roi_weight;
                        };

                        const auto normal_weight_on_stream =
                            [&](const lfs::core::TensorExecutionTarget stream) -> const lfs::core::Tensor& {
                            if (!normal_terms_weight.is_valid()) {
                                return roi_weight_on_stream(stream);
                            }
                            normal_terms_weight.sync_to_stream(stream);
                            normal_terms_weight.ptr<float>();
                            return normal_terms_weight;
                        };

                        const auto ensure_depth_grad_buffers =
                            [&](const lfs::core::Tensor& rendered_depth,
                                const lfs::core::TensorExecutionTarget stream,
                                const bool clear_for_accumulation) {
                                if (!active_depth_loss_grad.is_valid() ||
                                    active_depth_loss_grad.shape() != rendered_depth.shape() ||
                                    !active_depth_loss_grad_alpha.is_valid() ||
                                    active_depth_loss_grad_alpha.shape() != rendered_depth.shape()) {
                                    bool borrowed = false;
                                    if (lidar_priors_active_ && lidar_priors_ && !lidar_mono_fusion_possible) {
                                        const size_t np = rendered_depth.numel();
                                        auto g = lidar_priors_->borrow_scratch(3 * np, rendered_depth.shape());
                                        auto ga = lidar_priors_->borrow_scratch(4 * np, rendered_depth.shape());
                                        if (g.is_valid() && ga.is_valid()) {
                                            active_depth_loss_grad = std::move(g);
                                            active_depth_loss_grad_alpha = std::move(ga);
                                            borrowed = true;
                                        }
                                    }
                                    if (!borrowed) {
                                        if (!depth_loss_grad_.is_valid() ||
                                            depth_loss_grad_.shape() != rendered_depth.shape()) {
                                            depth_loss_grad_ = lfs::core::Tensor::empty(
                                                rendered_depth.shape(), lfs::core::Device::GPU);
                                        }
                                        if (!depth_loss_grad_alpha_.is_valid() ||
                                            depth_loss_grad_alpha_.shape() != rendered_depth.shape()) {
                                            depth_loss_grad_alpha_ = lfs::core::Tensor::empty(
                                                rendered_depth.shape(), lfs::core::Device::GPU);
                                        }
                                        active_depth_loss_grad = depth_loss_grad_;
                                        active_depth_loss_grad_alpha = depth_loss_grad_alpha_;
                                    }
                                }
                                active_depth_loss_grad.set_stream(stream);
                                active_depth_loss_grad_alpha.set_stream(stream);
                                if (clear_for_accumulation) {
                                    active_depth_loss_grad.zero_();
                                    active_depth_loss_grad_alpha.zero_();
                                }
                                depth_grad_buffers_active = true;
                            };

                        const auto ensure_normal_loss_grad =
                            [&](const lfs::core::TensorShape& normal_shape, const lfs::core::TensorExecutionTarget stream) {
                                if (!active_normal_loss_grad.is_valid() ||
                                    active_normal_loss_grad.shape() != normal_shape) {
                                    bool borrowed = false;
                                    if (lidar_priors_active_ && lidar_priors_) {
                                        auto g = lidar_priors_->borrow_scratch(0, normal_shape);
                                        if (g.is_valid()) {
                                            active_normal_loss_grad = std::move(g);
                                            borrowed = true;
                                        }
                                    }
                                    if (!borrowed) {
                                        if (!normal_loss_grad_.is_valid() ||
                                            normal_loss_grad_.shape() != normal_shape) {
                                            normal_loss_grad_ = lfs::core::Tensor::empty(
                                                normal_shape, lfs::core::Device::GPU);
                                        }
                                        active_normal_loss_grad = normal_loss_grad_;
                                    }
                                }
                                active_normal_loss_grad.set_stream(stream);
                            };

                        const bool gut_value_only_geom =
                            gsplat_frame && training_ops_->gsplat->value_only_geometry_grad &&
                            (step_params.surface_consistent_depth ||
                             (lidar_priors_active_ && step_params.lidar_depth_weight > 0.0f));
                        const bool value_only_geom =
                            ((fastgs_path && training_ops_->fast->value_only_geometry_grad) || gut_value_only_geom) &&
                            (lidar_priors_active_ ||
                             (step_params.max_flatness_ratio > 0.0f &&
                              step_params.max_flatness_ratio < 1.0f));
                        if (value_only_geom && fastgs_path) {
                            fused_extra_gradients.value_only_geometry_grad = true;
                        }
                        const auto merge_depth_grad_buffers = [&]() {
                            if (!depth_grad_buffers_active) {
                                return;
                            }
                            tile_grad_depth = active_depth_loss_grad;
                            if (value_only_geom) {
                                // Value-only geometry lane: keep depth/normal alpha-denominator
                                // gradients off opacity/transmittance so priors never induce fog.
                                return;
                            }
                            if (tile_grad_alpha.is_valid() && tile_grad_alpha.numel() > 0) {
                                auto existing_alpha_grad = tile_grad_alpha;
                                if (existing_alpha_grad.ndim() == 3 && existing_alpha_grad.shape()[0] == 1) {
                                    existing_alpha_grad = existing_alpha_grad.squeeze(0);
                                }
                                active_depth_loss_grad_alpha.add_(existing_alpha_grad);
                            }
                            tile_grad_alpha = active_depth_loss_grad_alpha;
                        };

                        const bool use_photometric_densify_map =
                            use_ssim_error && (view_lens || fit != nullptr || step_params.lambda_dssim > 0.0f);

                        // 1) Compute photometric loss (populates densification map in workspace when needed)
                        {
                            LFS_VRAM_SCOPE("train.photometric_loss");
                            LOG_VRAM_DIFF("train.photometric_loss");
                            const auto structure_map = prepare_target(corrected_image, mask_tile, use_mask);
                            apply_warp_validity();
                            const auto step_densify_map =
                                !use_photometric_densify_map
                                    ? lfs::gpu_ops::PhotoMaps::None
                                    : (step_params.densify_error_map ==
                                               lfs::core::param::DensifyErrorMap::SsimCs
                                           ? lfs::gpu_ops::PhotoMaps::ContrastStructure
                                           : lfs::gpu_ops::PhotoMaps::Ssim);
                            if (use_mask || roi_weight.is_valid() || structure_map.is_valid() ||
                                use_censored_clipping) {

                                auto result = compute_photometric_loss_with_mask(
                                    corrected_image, gt_tile, mask_tile, roi_weight, output.alpha,
                                    step_params, raw_loss_input, structure_map, iter, roi_from_render ? nullptr : cam,
                                    learning_fit, face, step_densify_map);
                                if (!result) {
                                    lfs::core::pop_gpu_range();
                                    lfs::core::pop_gpu_range();
                                    return lfs::from_legacy_expected<StepDisposition>(
                                               std::unexpected(result.error()),
                                               lfs::LegacyErrorContext{
                                                   .code = lfs::ErrorCode::Internal,
                                                   .domain = lfs::ErrorDomain::Training,
                                                   .operation = "photometric loss with mask",
                                                   .source = LFS_SOURCE_SITE_CURRENT(),
                                               })
                                        .error();
                                }
                                tile_loss = result->loss;
                                tile_grad = result->grad_corrected;
                                tile_grad_raw = result->grad_raw;
                                tile_raw_residual = result->raw_residual;
                                tile_grad_alpha = result->grad_alpha;
                                tile_mask_regularization_loss = result->mask_regularization_loss;
                                normal_terms_weight = result->normal_pixel_weight;
                                photometric_terms_weight = result->photometric_pixel_weight;
                            } else {
                                auto result = compute_photometric_loss_with_gradient(
                                    corrected_image, gt_tile, step_params, raw_loss_input, iter, learning_fit,
                                    step_densify_map);
                                if (!result) {
                                    lfs::core::pop_gpu_range();
                                    lfs::core::pop_gpu_range();
                                    return lfs::from_legacy_expected<StepDisposition>(
                                               std::unexpected(result.error()),
                                               lfs::LegacyErrorContext{
                                                   .code = lfs::ErrorCode::Internal,
                                                   .domain = lfs::ErrorDomain::Training,
                                                   .operation = "photometric loss with gradient",
                                                   .source = LFS_SOURCE_SITE_CURRENT(),
                                               })
                                        .error();
                                }
                                tile_loss = result->loss;
                                tile_grad = result->grad_corrected;
                                tile_grad_raw = result->grad_raw;
                                tile_raw_residual = result->raw_residual;
                            }
                            if (roi_report_weight.is_valid()) {
                                region_image_loss = report_region_image_loss(
                                    corrected_image, raw_loss_input, gt_tile, mask_tile, roi_report_weight,
                                    structure_map, step_params, iter, tile_mask_regularization_loss,
                                    roi_from_render ? nullptr : cam);
                                reported_image_loss = tile_loss;
                            }
                            image_loss_gpu = tile_loss;
                            mask_penalty_gpu = tile_mask_regularization_loss;
                        }

                        // Release the full-resolution appearance-corrected image immediately when no
                        // downstream error-map consumer will read it (blur-tolerant MRNF steps,
                        // non-MRNF SSIM steps, and post-refinement steps).
                        const bool need_corrected_image_for_error_map =
                            use_pixel_error_densification &&
                            (!use_photometric_densify_map ||
                             (core::param::is_mrnf_strategy(step_params.strategy) && !(blur_sigma_ > 0.0f)));
                        if (!need_corrected_image_for_error_map) {
                            corrected_image = {};
                        }

                        const auto encode_user_mask_f32 = [&](const lfs::core::Tensor& raw_mask,
                                                              const int target_h, const int target_w,
                                                              const int tx, const int ty) -> lfs::core::Tensor {
                            if (!use_mask || !raw_mask.is_valid() ||
                                (step_params.mask_mode != lfs::core::param::MaskMode::Ignore &&
                                 step_params.mask_mode != lfs::core::param::MaskMode::Segment &&
                                 step_params.mask_mode != lfs::core::param::MaskMode::SegmentAndIgnore)) {
                                return {};
                            }
                            lfs::core::Tensor m = raw_mask;
                            if (m.ndim() == 3 && m.shape()[0] == 1)
                                m = m.squeeze(0);
                            if (m.ndim() != 2)
                                return {};
                            if (m.device() != lfs::core::Device::GPU)
                                m = m.gpu();
                            if (m.shape()[0] != static_cast<size_t>(target_h) ||
                                m.shape()[1] != static_cast<size_t>(target_w)) {
                                if (tx >= 0 && ty >= 0 &&
                                    static_cast<size_t>(ty + target_h) <= m.shape()[0] &&
                                    static_cast<size_t>(tx + target_w) <= m.shape()[1]) {
                                    m = m.slice(0, ty, ty + target_h).slice(1, tx, tx + target_w);
                                } else {
                                    return {};
                                }
                            }
                            if (step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore) {
                                const float keep_min =
                                    (m.dtype() == lfs::core::DataType::UInt8 ||
                                     m.dtype() == lfs::core::DataType::Bool)
                                        ? 250.0f
                                        : lfs::training::kernels::kMaskKeepMin;
                                return m.gt(keep_min).to(lfs::core::DataType::Float32).contiguous();
                            }
                            if (m.dtype() == lfs::core::DataType::UInt8 ||
                                m.dtype() == lfs::core::DataType::Bool) {
                                return m.gt(0.0f).to(lfs::core::DataType::Float32).contiguous();
                            }
                            return m.ge(0.5f).to(lfs::core::DataType::Float32).contiguous();
                        };

                        const auto compose_binary_mask_f32 = [](lfs::core::Tensor& dst,
                                                                const lfs::core::Tensor& validity) {
                            if (!validity.is_valid())
                                return;
                            const auto valid_f32 =
                                validity.dtype() == lfs::core::DataType::Float32
                                    ? validity
                                    : validity.to(lfs::core::DataType::Float32);
                            dst = dst.is_valid() ? (dst * valid_f32).contiguous() : valid_f32;
                        };

                        // The terms along each pixel's ray, which only some FastGS backends have.
                        auto& ray_terms = fused_extra_gradients.coherence;
                        const bool ray_terms_available = fastgs_path && training_ops_->fast->depth_coherence;
                        const int tx = fast_frame.tile.x;
                        const int ty = fast_frame.tile.y;
                        const lfs::gpu_ops::HW camera_size{cam->image_height(), cam->image_width()};
                        bool lidar_priors_projected = false;
                        bool lidar_normals_projected = false;
                        lfs::core::Tensor lidar_solid_depth_tile;
                        lfs::core::Tensor lidar_band_depth_tile;
                        lfs::core::Tensor zconc_valid_mask_tile;
                        const bool depth_loss_enabled =
                            step_params.use_depth_loss &&
                            (step_params.depth_loss_weight > 0.0f ||
                             (lidar_priors_active_ && step_params.lidar_depth_weight > 0.0f));
                        const bool lidar_prior_due = lidar_prior_step_due(iter);
                        const bool lidar_late_anchor_due = lidar_depth_anchor_due(iter);
                        const bool lidar_depth_due = lidar_prior_due || lidar_late_anchor_due;
                        const bool need_lidar_normals =
                            normal_supervision_started && step_params.normal_loss_weight > 0.0f &&
                            output.normal.is_valid() && output.normal.numel() > 0;
                        if ((run_fastgs_gaussian_backward || run_gut_gaussian_backward) &&
                            lidar_priors_active_ && lidar_priors_ &&
                            ((lidar_depth_due && depth_loss_enabled &&
                              output.depth.is_valid() && output.depth.numel() > 0) ||
                             need_lidar_normals)) {
                            const int proj_h = output.depth.is_valid() && output.depth.numel() > 0
                                                   ? static_cast<int>(output.depth.shape()[output.depth.ndim() - 2])
                                                   : static_cast<int>(output.normal.shape()[1]);
                            const int proj_w = output.depth.is_valid() && output.depth.numel() > 0
                                                   ? static_cast<int>(output.depth.shape()[output.depth.ndim() - 1])
                                                   : static_cast<int>(output.normal.shape()[2]);
                            const lfs::gpu_ops::LidarTile projected_tile{
                                .tile = {proj_h, proj_w},
                                .tile_x = tx,
                                .tile_y = ty,
                                .full = camera_size};
                            lidar_priors_projected = lidar_priors_->ops().project(
                                lidar_priors_->state(), *cam, projected_tile, lidar_depth_buffer_,
                                need_lidar_normals ? &lidar_normal_buffer_ : nullptr,
                                need_lidar_normals ? &lidar_normal_conf_buffer_ : nullptr);
                            lidar_normals_projected = lidar_priors_projected && need_lidar_normals;
                            if (lidar_priors_projected && lidar_prior_due && step_params.lidar_solid_field &&
                                lidar_priors_->has_solid_field() &&
                                skybox_ && !skybox_->is_closed_black() && skybox_->values().is_valid() &&
                                iter >= 1500 && iter <= 6000 && gt_tile.is_valid()) {
                                lfs::core::Tensor frame_exposure;
                                if (ppisp_ && step_params.ppisp_active() && ppisp_->isFinalized())
                                    frame_exposure = ppisp_->frame_exposure_ev(ppisp_frame_uid(*cam));
                                lfs::core::Tensor transient_mask = encode_user_mask_f32(mask_tile, proj_h, proj_w, tx, ty);
                                if (fit && fit->validity().is_valid())
                                    compose_binary_mask_f32(transient_mask, fit->validity());
                                lidar_priors_->ops().vote_transients(
                                    lidar_priors_->state(), *cam, projected_tile, skybox_->up_axis(),
                                    {.photo = gt_tile,
                                     .sky_coefficients = skybox_->values(),
                                     .sky_degree = skybox_->degree(),
                                     .exposure = frame_exposure,
                                     .mask = transient_mask,
                                     .lidar_depth = lidar_depth_buffer_});
                            }
                            if (ray_terms_available && !in_popspa && !in_sparsification) {
                                const float los_view_weight = temporal_fastgs ? view_weight : 1.0f;
                                bool set_lidar_ray_grid = false;
                                const bool los_using_solid_depth =
                                    lidar_solid_labels_valid && lidar_solid_depth_buffer_.is_valid() &&
                                    lidar_solid_depth_buffer_.numel() == output.depth.numel();
                                const auto& los_depth_buf =
                                    los_using_solid_depth ? lidar_solid_depth_buffer_ : lidar_depth_buffer_;
                                if (lidar_priors_projected && lidar_prior_due &&
                                    ray_terms.weight > 0.0f &&
                                    los_depth_buf.is_valid() && output.depth.is_valid() &&
                                    los_depth_buf.numel() == output.depth.numel()) {
                                    ray_terms.lidar_depth = los_depth_buf;
                                    if (los_using_solid_depth && lidar_behind_porous_mask_.is_valid() &&
                                        lidar_behind_porous_mask_.numel() == output.depth.numel()) {
                                        ray_terms.line_of_sight_block = lidar_behind_porous_mask_;
                                    }
                                    // Step-averaged 0.10 on stride-4 SOLID-only zconc steps -> 0.40 on active steps
                                    // (never X-ray carving porous bushes, trees, or grazing grass).
                                    ray_terms.line_of_sight_weight = 0.40f * los_view_weight;
                                    const auto& band_splats = lidar_priors_->masks().solid_band;
                                    if (step_params.lidar_solid_field && band_splats.is_valid() &&
                                        band_splats.numel() == static_cast<size_t>(strategy_->get_model().size()))
                                        ray_terms.band_splats = band_splats;
                                    set_lidar_ray_grid = true;
                                }
                                constexpr int kSolidStartIter = 1500;
                                constexpr int kSolidFullIter = 4500;
                                constexpr int kSolidStride = kLidarPriorStride;
                                const auto& active_solid_depth =
                                    lidar_seal_depth_buffer_.is_valid() ? lidar_seal_depth_buffer_ : lidar_solid_depth_buffer_;
                                if (lidar_solid_labels_valid && step_params.lidar_solid_field &&
                                    step_params.lidar_solid_opacity > 0.0f &&
                                    iter >= kSolidStartIter && lidar_prior_due &&
                                    active_solid_depth.is_valid() && output.alpha.is_valid()) {
                                    const float solid_ramp = std::clamp(
                                        static_cast<float>(iter - kSolidStartIter) /
                                            static_cast<float>(kSolidFullIter - kSolidStartIter),
                                        0.0f, 1.0f);
                                    if (solid_ramp > 0.0f) {
                                        if (tx == 0 && ty == 0 &&
                                            active_solid_depth.shape()[0] == static_cast<size_t>(proj_h) &&
                                            active_solid_depth.shape()[1] == static_cast<size_t>(proj_w)) {
                                            lidar_solid_depth_tile = active_solid_depth;
                                        } else if (tx >= 0 && ty >= 0 &&
                                                   static_cast<size_t>(ty + proj_h) <= active_solid_depth.shape()[0] &&
                                                   static_cast<size_t>(tx + proj_w) <= active_solid_depth.shape()[1]) {
                                            lidar_solid_depth_tile = active_solid_depth
                                                                         .slice(0, ty, ty + proj_h)
                                                                         .slice(1, tx, tx + proj_w)
                                                                         .contiguous();
                                        }
                                        if (lidar_solid_depth_tile.is_valid() &&
                                            lidar_solid_depth_tile.numel() == output.alpha.numel()) {
                                            ray_terms.solid_depth = lidar_solid_depth_tile;
                                            ray_terms.solid_weight =
                                                step_params.lidar_solid_opacity * static_cast<float>(kSolidStride) *
                                                solid_ramp * los_view_weight;
                                            set_lidar_ray_grid = true;
                                        }
                                    }
                                }
                                if (set_lidar_ray_grid) {
                                    const auto los_ray_grid = render_ray_grid(tx, ty);
                                    // Only prepared views need radial-to-z conversion. Native fisheyes compare ranges.
                                    ray_terms.radial_depth = los_ray_grid.has_value();
                                    if (los_ray_grid)
                                        ray_terms.ray_intrinsics = {los_ray_grid->fx, los_ray_grid->fy,
                                                                    los_ray_grid->cx, los_ray_grid->cy};
                                }
                            }
                        } else if (run_fastgs_gaussian_backward && !lidar_solid_labels_valid && sfm_seal_labels_valid &&
                                   skybox_ && !skybox_->has_sfm_support() &&
                                   !in_popspa && !in_sparsification && ray_terms_available &&
                                   sfm_seal_depth_buffer_.is_valid() && output.alpha.is_valid()) {
                            constexpr int kSfmSealStartIter = 1500;
                            constexpr int kSfmSealFullIter = 4500;
                            constexpr int kSfmSealStride = 2;
                            if (iter >= kSfmSealStartIter && (iter % kSfmSealStride == 0)) {
                                const float seal_ramp = std::clamp(
                                    static_cast<float>(iter - kSfmSealStartIter) /
                                        static_cast<float>(kSfmSealFullIter - kSfmSealStartIter),
                                    0.0f, 1.0f);
                                if (seal_ramp > 0.0f) {
                                    const int proj_h = static_cast<int>(output.alpha.shape()[output.alpha.ndim() - 2]);
                                    const int proj_w = static_cast<int>(output.alpha.shape()[output.alpha.ndim() - 1]);
                                    if (tx == 0 && ty == 0 &&
                                        sfm_seal_depth_buffer_.shape()[0] == static_cast<size_t>(proj_h) &&
                                        sfm_seal_depth_buffer_.shape()[1] == static_cast<size_t>(proj_w)) {
                                        lidar_solid_depth_tile = sfm_seal_depth_buffer_;
                                    } else if (tx >= 0 && ty >= 0 &&
                                               static_cast<size_t>(ty + proj_h) <= sfm_seal_depth_buffer_.shape()[0] &&
                                               static_cast<size_t>(tx + proj_w) <= sfm_seal_depth_buffer_.shape()[1]) {
                                        lidar_solid_depth_tile = sfm_seal_depth_buffer_
                                                                     .slice(0, ty, ty + proj_h)
                                                                     .slice(1, tx, tx + proj_w)
                                                                     .contiguous();
                                    }
                                    if (lidar_solid_depth_tile.is_valid() &&
                                        lidar_solid_depth_tile.numel() == output.alpha.numel()) {
                                        ray_terms.solid_depth = lidar_solid_depth_tile;
                                        const float view_w = temporal_fastgs ? view_weight : 1.0f;
                                        ray_terms.solid_weight =
                                            0.35f * static_cast<float>(kSfmSealStride) * seal_ramp * view_w;
                                        if (!lidar_priors_active_) {
                                            ray_terms.carve_center = sky_capture_center_;
                                            ray_terms.carve_radius = sky_capture_radius_;
                                            const size_t cur_n = static_cast<size_t>(strategy_->get_model().size());
                                            auto& votes = skybox_->sky_votes();
                                            if (step_params.bg_mode == lfs::core::param::BackgroundMode::Skysphere &&
                                                votes.views >= 48 && votes.fg.is_valid() && votes.sky.is_valid() &&
                                                votes.fg.numel() == cur_n && votes.sky.numel() == cur_n) {
                                                ray_terms.votes_foreground = votes.fg;
                                                ray_terms.votes_sky = votes.sky;
                                            }
                                        }
                                        ray_terms.radial_depth = false;
                                    }
                                }
                            }
                        }

                        // Continue front-surface band_tau completeness on measured eroded LiDAR walls
                        // after lidar_depth_prior_active ends at 45% without modifying sky classification
                        // or foreground sealing masks. When post-45% SfM sealing runs on iter % 2 == 0,
                        // evaluate band_tau at the same stride-2 cadence (with stride-2 weight scaling
                        // for identical step-averaged strength) so measured walls never receive unguarded
                        // sky carving on iter % 4 == 2.
                        if (run_fastgs_gaussian_backward && !in_popspa && !in_sparsification &&
                            lidar_priors_active_ && lidar_priors_ &&
                            !lidar_depth_prior_active(iter) &&
                            step_skybox_active && !rgba_solid_composite &&
                            !closed_black_skybox && !has_external_skybox_mask &&
                            step_params.lidar_solid_field && lidar_priors_->has_solid_field() &&
                            step_params.lidar_solid_opacity > 0.0f &&
                            !(lidar_solid_labels_valid && ray_terms.solid_weight > 0.0f) &&
                            ray_terms_available && output.alpha.is_valid()) {
                            constexpr int kBandStartIter = 1500;
                            constexpr int kBandFullIter = 4500;
                            const bool sfm_seal_this_iter =
                                !lidar_solid_labels_valid && sfm_seal_labels_valid &&
                                ray_terms.solid_depth.is_valid() &&
                                ray_terms.solid_weight > 0.0f;
                            const int band_stride = sfm_seal_this_iter ? 2 : kLidarPriorStride;
                            const bool band_due = sfm_seal_this_iter || (iter % kLidarPriorStride == 0);
                            if (iter >= kBandStartIter && band_due) {
                                const float band_ramp = std::clamp(
                                    static_cast<float>(iter - kBandStartIter) /
                                        static_cast<float>(kBandFullIter - kBandStartIter),
                                    0.0f, 1.0f);
                                if (band_ramp > 0.0f) {
                                    const int proj_h = static_cast<int>(output.alpha.shape()[output.alpha.ndim() - 2]);
                                    const int proj_w = static_cast<int>(output.alpha.shape()[output.alpha.ndim() - 1]);
                                    const bool expect_radial =
                                        cam->is_undistort_prepared() &&
                                        lfs::core::keeps_ray_distance(cam->undistort_params());
                                    const auto band_ray_grid = render_ray_grid(tx, ty);
                                    const bool ray_grid_ok =
                                        !expect_radial ||
                                        (band_ray_grid && band_ray_grid->fx > 0.0f && band_ray_grid->fy > 0.0f);
                                    if (ray_grid_ok) {
                                        if (lidar_solid_labels_valid) {
                                            if (lidar_solid_depth_buffer_.is_valid()) {
                                                if (tx == 0 && ty == 0 &&
                                                    lidar_solid_depth_buffer_.shape()[0] == static_cast<size_t>(proj_h) &&
                                                    lidar_solid_depth_buffer_.shape()[1] == static_cast<size_t>(proj_w)) {
                                                    lidar_band_depth_tile = lidar_solid_depth_buffer_;
                                                } else if (tx >= 0 && ty >= 0 &&
                                                           static_cast<size_t>(ty + proj_h) <= lidar_solid_depth_buffer_.shape()[0] &&
                                                           static_cast<size_t>(tx + proj_w) <= lidar_solid_depth_buffer_.shape()[1]) {
                                                    lidar_band_depth_tile = lidar_solid_depth_buffer_
                                                                                .slice(0, ty, ty + proj_h)
                                                                                .slice(1, tx, tx + proj_w)
                                                                                .contiguous();
                                                }
                                            }
                                        } else if (lidar_priors_->ops().project_solid_depth(
                                                       lidar_priors_->state(), *cam,
                                                       {.tile = {proj_h, proj_w}, .tile_x = tx, .tile_y = ty, .full = camera_size},
                                                       lidar_band_depth_buffer_)) {
                                            lidar_band_depth_tile = lidar_band_depth_buffer_;
                                        }
                                        if (lidar_band_depth_tile.is_valid() &&
                                            lidar_band_depth_tile.numel() == output.alpha.numel()) {
                                            ray_terms.band_depth = lidar_band_depth_tile;
                                            const float view_w = temporal_fastgs ? view_weight : 1.0f;
                                            ray_terms.band_weight =
                                                step_params.lidar_solid_opacity * static_cast<float>(band_stride) *
                                                band_ramp * view_w;
                                            ray_terms.radial_depth = expect_radial;
                                            if (expect_radial)
                                                ray_terms.ray_intrinsics = {band_ray_grid->fx, band_ray_grid->fy,
                                                                            band_ray_grid->cx, band_ray_grid->cy};
                                        }
                                    }
                                }
                            }
                        }

                        // Enable conservative tangential gap-closing band_tau -> grad_conic strictly
                        // on measured LiDAR solid wall pixels (never on sentinels, sky, or masked pixels).
                        if (run_fastgs_gaussian_backward &&
                            // The band conic term shares RGB's pose input. Keep scalar penalties on native pose steps.
                            (fastgs_pinhole_render() || !fused_extra_gradients.grad_w2c.is_valid() ||
                             !fused_extra_gradients.value_only_geometry_grad) &&
                            ((lidar_solid_labels_valid && ray_terms.solid_weight > 0.0f) ||
                             ray_terms.band_weight > 0.0f)) {
                            ray_terms.band_conic_scale = 0.5f;
                        }

                        // Mask-gate ALL zconc_backward terms (depth coherence, LiDAR LOS carving,
                        // solid/band_tau sealing, and sky carving) on ignored pixels.
                        const bool needs_depth_mask = run_fastgs_gaussian_backward &&
                                                      (ray_terms.weight > 0.f || ray_terms.line_of_sight_weight > 0.f ||
                                                       ray_terms.solid_weight > 0.f || ray_terms.band_weight > 0.f);
                        if (needs_depth_mask && output.alpha.is_valid()) {
                            const int proj_h = static_cast<int>(output.alpha.shape()[output.alpha.ndim() - 2]);
                            const int proj_w = static_cast<int>(output.alpha.shape()[output.alpha.ndim() - 1]);
                            zconc_valid_mask_tile = encode_user_mask_f32(mask_tile, proj_h, proj_w, tx, ty);
                            if (native_validity.is_valid())
                                compose_binary_mask_f32(zconc_valid_mask_tile, native_validity);
                            if (fit && fit->validity().is_valid())
                                compose_binary_mask_f32(zconc_valid_mask_tile, fit->validity());
                            ray_terms.valid_pixels = zconc_valid_mask_tile;
                        }

                        lfs::core::Tensor cached_mono_depth_tile;
                        int cached_mono_depth_h = 0;
                        int cached_mono_depth_w = 0;
                        int cached_mono_depth_tx = -1;
                        int cached_mono_depth_ty = -1;
                        const auto get_mono_depth_tile = [&](const int target_h, const int target_w,
                                                             const int tile_x, const int tile_y) -> const lfs::core::Tensor& {
                            if (cached_mono_depth_tile.is_valid() &&
                                cached_mono_depth_h == target_h && cached_mono_depth_w == target_w &&
                                cached_mono_depth_tx == tile_x && cached_mono_depth_ty == tile_y) {
                                return cached_mono_depth_tile;
                            }
                            cached_mono_depth_tile = {};
                            if (!pipelined_depth_.is_valid() || pipelined_depth_.numel() == 0) {
                                return cached_mono_depth_tile;
                            }
                            lfs::core::Tensor md = pipelined_depth_;
                            if (md.ndim() == 3 && md.shape()[0] == 1)
                                md = md.squeeze(0);
                            if (md.device() != lfs::core::Device::GPU)
                                md = md.gpu();
                            if (!md.is_contiguous())
                                md = md.contiguous();
                            if (fit)
                                md = fit->follow(md, false);
                            const int full_h = cam->image_height();
                            const int full_w = cam->image_width();
                            if (md.ndim() == 2) {
                                if (pipelined_depth_own_size_) {
                                    md = lfs::core::fit_image_prior(
                                        md, pipelined_prior_target_height_, pipelined_prior_target_width_,
                                        full_h, full_w, /*normal=*/false);
                                } else if (md.shape()[0] != static_cast<size_t>(full_h) ||
                                           md.shape()[1] != static_cast<size_t>(full_w)) {
                                    md = lfs::core::fit_image_prior(
                                        md, static_cast<int>(md.shape()[0]), static_cast<int>(md.shape()[1]),
                                        full_h, full_w, /*normal=*/false);
                                }
                                if ((tile_x != 0 || tile_y != 0 || target_h != full_h || target_w != full_w) &&
                                    tile_x >= 0 && tile_y >= 0 &&
                                    tile_y + target_h <= full_h && tile_x + target_w <= full_w) {
                                    md = md.slice(0, tile_y, tile_y + target_h)
                                             .slice(1, tile_x, tile_x + target_w)
                                             .contiguous();
                                }
                                if (md.shape()[0] == static_cast<size_t>(target_h) &&
                                    md.shape()[1] == static_cast<size_t>(target_w)) {
                                    cached_mono_depth_tile = std::move(md);
                                    cached_mono_depth_h = target_h;
                                    cached_mono_depth_w = target_w;
                                    cached_mono_depth_tx = tile_x;
                                    cached_mono_depth_ty = tile_y;
                                }
                            }
                            return cached_mono_depth_tile;
                        };

                        if ((run_fastgs_gaussian_backward || run_gut_gaussian_backward) &&
                            depth_loss_enabled &&
                            (!lidar_priors_active_ || lidar_depth_due) &&
                            output.depth.is_valid() &&
                            output.depth.numel() > 0 &&
                            output.alpha.is_valid() &&
                            output.alpha.numel() > 0) {
                            LFS_VRAM_SCOPE("train.depth_loss");
                            LOG_VRAM_DIFF("train.depth_loss");

                            lfs::core::Tensor target_depth;
                            bool depth_own_size = false;
                            bool depth_from_lidar = false;
                            if (lidar_priors_projected && lidar_depth_buffer_.is_valid() && lidar_depth_buffer_.numel() > 0) {
                                target_depth = lidar_depth_buffer_;
                                depth_from_lidar = true;
                            } else if (pipelined_depth_.is_valid() && pipelined_depth_.numel() > 0) {
                                target_depth = pipelined_depth_;
                                depth_own_size = pipelined_depth_own_size_;
                            } else if (cam->has_depth()) {
                                target_depth = cam->read_depth_prior(
                                    params_.dataset.resize_factor,
                                    params_.dataset.max_width);
                            }

                            if (target_depth.is_valid() && target_depth.numel() > 0) {
                                if (target_depth.ndim() == 3 && target_depth.shape()[0] == 1) {
                                    target_depth = target_depth.squeeze(0);
                                }
                                if (target_depth.device() != lfs::core::Device::GPU) {
                                    target_depth = target_depth.gpu();
                                }
                                if (!target_depth.is_contiguous()) {
                                    target_depth = target_depth.contiguous();
                                }
                                // Image-derived priors are registered to the photograph, so they follow it through the field.
                                // GPU-projected LiDAR priors are already in the nominal 3D camera frame.
                                if (fit && !depth_from_lidar)
                                    target_depth = fit->follow(target_depth, false);

                                lfs::core::Tensor rendered_depth = output.depth;
                                if (rendered_depth.ndim() == 3 && rendered_depth.shape()[0] == 1) {
                                    rendered_depth = rendered_depth.squeeze(0);
                                }
                                if (!rendered_depth.is_contiguous()) {
                                    rendered_depth = rendered_depth.contiguous();
                                }

                                lfs::core::Tensor rendered_alpha = output.alpha;
                                if (rendered_alpha.ndim() == 3 && rendered_alpha.shape()[0] == 1) {
                                    rendered_alpha = rendered_alpha.squeeze(0);
                                }
                                if (!rendered_alpha.is_contiguous()) {
                                    rendered_alpha = rendered_alpha.contiguous();
                                }

                                const lfs::core::TensorExecutionTarget depth_stream = lfs::core::TensorExecutionTarget::current();
                                rendered_depth.sync_to_stream(depth_stream);
                                rendered_alpha.sync_to_stream(depth_stream);
                                target_depth.sync_to_stream(depth_stream);

                                if (!depth_from_lidar && target_depth.ndim() == 2 && rendered_depth.ndim() == 2) {
                                    const int render_h = static_cast<int>(rendered_depth.shape()[0]);
                                    const int render_w = static_cast<int>(rendered_depth.shape()[1]);
                                    const RenderWindow window{
                                        .full_width = coarse_active ? render_w : cam->image_width(),
                                        .full_height = coarse_active ? render_h : cam->image_height(),
                                        .x0 = tx,
                                        .y0 = ty,
                                        .width = render_w,
                                        .height = render_h,
                                    };
                                    target_depth = fit_prior_to_window(
                                        std::move(target_depth), depth_own_size,
                                        pipelined_prior_target_height_, pipelined_prior_target_width_, window);
                                }

                                const bool depth_shape_matches =
                                    target_depth.is_valid() &&
                                    target_depth.ndim() == 2 &&
                                    rendered_depth.ndim() == 2 &&
                                    rendered_alpha.ndim() == 2 &&
                                    target_depth.shape()[0] == rendered_depth.shape()[0] &&
                                    target_depth.shape()[1] == rendered_depth.shape()[1] &&
                                    target_depth.shape()[0] == rendered_alpha.shape()[0] &&
                                    target_depth.shape()[1] == rendered_alpha.shape()[1];

                                if (depth_shape_matches) {
                                    const size_t num_depth_pixels = rendered_depth.numel();
                                    const size_t depth_partials =
                                        lfs::training::kernels::depth_loss_partial_count(num_depth_pixels);
                                    const int total_iterations =
                                        std::max(1, step_params.resolved_total_iterations());
                                    const float depth_progress =
                                        std::min(static_cast<float>(iter) / static_cast<float>(total_iterations), 1.0f);
                                    const bool late_anchor_only =
                                        depth_from_lidar && !lidar_depth_prior_active(iter);
                                    const bool use_metric_huber =
                                        depth_from_lidar && step_params.lidar_depth_weight > 0.0f &&
                                        training_ops_->geometry->metric_depth;
                                    float depth_weight_now = 0.0f;
                                    if (depth_from_lidar) {
                                        const int lidar_total = std::max(1, get_total_iterations());
                                        const int lidar_prior_end = std::max(1, (lidar_total * 45) / 100);
                                        const float floor_frac = std::clamp(params_.optimization.lidar_depth_late_floor, 0.0f, 1.0f);
                                        const float base_w = use_metric_huber ? step_params.lidar_depth_weight
                                                                              : step_params.depth_loss_weight;
                                        if (iter < lidar_prior_end) {
                                            const float t = static_cast<float>(iter) / static_cast<float>(lidar_prior_end);
                                            const float env =
                                                floor_frac + (1.0f - floor_frac) * 0.5f * (1.0f + std::cos(3.14159265f * t));
                                            // Stride-4 active steps use 2x weight (gentle step-averaged anchor).
                                            depth_weight_now = base_w * 2.0f * env;
                                        } else if (floor_frac > 0.0f) {
                                            // Stride-8 post-45% late anchor uses 4x weight so the step-averaged
                                            // schedule (4/8 * base_w * f == 2/4 * base_w * f) is C1-continuous at 45%.
                                            depth_weight_now = base_w * 4.0f * floor_frac;
                                        }
                                    } else {
                                        depth_weight_now =
                                            step_params.depth_loss_weight *
                                            std::pow(kDepthLossFinalScale, depth_progress);
                                    }

                                    if (!depth_loss_scalar_.is_valid()) {
                                        depth_loss_scalar_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::GPU);
                                    }
                                    depth_loss_scalar_.set_stream(depth_stream);
                                    if (!depth_loss_partials_.is_valid() ||
                                        depth_loss_partials_.shape()[0] != depth_partials) {
                                        depth_loss_partials_ = lfs::core::Tensor::empty({depth_partials}, lfs::core::Device::GPU);
                                    }
                                    depth_loss_partials_.set_stream(depth_stream);

                                    lfs::training::kernels::DepthAnchor metric_anchor{};
                                    const lfs::training::kernels::DepthAnchor* depth_anchor = nullptr;
                                    const float sidecar_qstep =
                                        depth_from_lidar ? 0.0f : cam->depth_prior_quantization_step();
                                    const auto alignment = depth_target_alignment(
                                        depth_from_lidar, is_metric_depth_mode(step_params.depth_loss_mode),
                                        sidecar_qstep);
                                    if (alignment == DepthTargetAlignment::Identity) {
                                        metric_anchor.valid = true;
                                        metric_anchor.model = 1; // linear depth (meters)
                                        metric_anchor.scale = 1.0f;
                                        metric_anchor.shift = 0.0f;
                                        metric_anchor.floor = lidar_priors_
                                                                  ? lidar_priors_->info().median_depth_floor
                                                                  : 0.25f;
                                        metric_anchor.metric = true;
                                        depth_anchor = &metric_anchor;
                                    } else if (alignment == DepthTargetAlignment::FittedAnchor &&
                                               depth_anchor_fit_attempted_) {
                                        if (const auto anchor_it = depth_anchors_.find(cam->uid());
                                            anchor_it != depth_anchors_.end()) {
                                            depth_anchor = &anchor_it->second;
                                        }
                                    }
                                    if (depth_weight_now > 0.0f &&
                                        (use_metric_huber || (depth_anchor != nullptr && depth_anchor->valid))) {
                                        ensure_depth_grad_buffers(rendered_depth, depth_stream, false);
                                        const int depth_width = static_cast<int>(rendered_depth.shape()[1]);
                                        const int depth_height = static_cast<int>(rendered_depth.shape()[0]);
                                        // ±2cm metric deadband for LiDAR depth prior absorbs Livox SLAM range
                                        // bias so close walls lock onto exact multi-view camera triangulation
                                        // without parallax blur while still suppressing >2cm floaters cleanly.
                                        const float depth_prior_qstep =
                                            depth_from_lidar ? 0.04f : cam->depth_prior_quantization_step();
                                        const lfs::core::Tensor depth_pixel_weight =
                                            normal_weight_on_stream(depth_stream);
                                        const auto& geometry = *training_ops_->geometry;
                                        lfs::core::Tensor depth_confidence;
                                        if (depth_from_lidar && !late_anchor_only && lidar_priors_->ops().fit_mono_depth &&
                                            lidar_priors_->ops().fuse_mono_depth &&
                                            (use_metric_huber || geometry.depth_confidence)) {
                                            const auto& mono_depth_tile = get_mono_depth_tile(
                                                depth_height, depth_width, tx, ty);
                                            if (mono_depth_tile.is_valid()) {
                                                const lfs::gpu_ops::LidarMonoDepth fusion{};
                                                // Fit per view (not per fisheye photo) because monocular
                                                // depth runs per pinhole face and a close foreground
                                                // distractor on one face can shift that face's scale.
                                                const int anchor_key = cam->uid();
                                                const int max_attempts = 1;
                                                auto anchor_it = lidar_mono_depth_anchors_.find(anchor_key);
                                                const bool have_valid_anchor =
                                                    anchor_it != lidar_mono_depth_anchors_.end() &&
                                                    anchor_it->second.valid;
                                                int& attempts = lidar_mono_depth_anchor_attempts_[anchor_key];
                                                if (!have_valid_anchor && attempts < max_attempts &&
                                                    tx == 0 && ty == 0) {
                                                    ++attempts;
                                                    const auto fitted = lidar_priors_->ops().fit_mono_depth(
                                                        target_depth, mono_depth_tile, depth_pixel_weight, fusion);
                                                    anchor_it = lidar_mono_depth_anchors_.insert_or_assign(
                                                                                             anchor_key, fitted)
                                                                    .first;
                                                    if (fitted.valid) {
                                                        ++lidar_mono_depth_anchors_accepted_;
                                                    } else {
                                                        ++lidar_mono_depth_anchors_rejected_;
                                                    }
                                                    const int total_fitted = lidar_mono_depth_anchors_accepted_ +
                                                                             lidar_mono_depth_anchors_rejected_;
                                                    if (total_fitted == 1 || total_fitted % 100 == 0) {
                                                        LOG_INFO("LiDAR + monocular depth anchor fit ({} accepted, {} rejected; "
                                                                 "last key={} valid={} model={} corr={:.3f} inliers={})",
                                                                 lidar_mono_depth_anchors_accepted_,
                                                                 lidar_mono_depth_anchors_rejected_,
                                                                 anchor_key, fitted.valid ? 1 : 0,
                                                                 fitted.model == 1 ? "linear" : "disparity",
                                                                 fitted.corr, fitted.samples);
                                                    }
                                                }
                                                if (anchor_it != lidar_mono_depth_anchors_.end() &&
                                                    anchor_it->second.valid) {
                                                    const size_t np = target_depth.numel();
                                                    active_fused_depth =
                                                        lidar_priors_->borrow_scratch(3 * np, target_depth.shape());
                                                    active_fused_depth_weight =
                                                        lidar_priors_->borrow_scratch(4 * np, target_depth.shape());
                                                    const bool borrowed =
                                                        active_fused_depth.is_valid() && active_fused_depth_weight.is_valid();
                                                    auto& fused_depth = borrowed ? active_fused_depth : lidar_fused_depth_buffer_;
                                                    auto& fused_weight = borrowed ? active_fused_depth_weight : lidar_fused_depth_weight_;
                                                    lidar_priors_->ops().fuse_mono_depth(
                                                        target_depth, mono_depth_tile, depth_pixel_weight,
                                                        anchor_it->second, fused_depth, fused_weight, fusion);
                                                    target_depth = fused_depth;
                                                    depth_confidence = fused_weight;
                                                }
                                            }
                                        }
                                        lfs::core::pin_operands(
                                            {&rendered_depth, &rendered_alpha, &target_depth, &depth_confidence});
                                        const auto ray_grid = render_ray_grid(tx, ty);
                                        const bool depth_wrap_x =
                                            gsplat_frame && gsplat_saved_.equirectangular &&
                                            tx == 0 && depth_width == render_full_width;
                                        if (use_metric_huber) {
                                            lfs::gpu_ops::MetricDepthParams metric{
                                                .weight = depth_weight_now,
                                                .ray_grid = ray_grid ? &*ray_grid : nullptr,
                                                .confidence = depth_confidence};
                                            metric.options.wrap_horizontal = depth_wrap_x;
                                            geometry.metric_depth(
                                                rendered_depth, rendered_alpha, target_depth, depth_pixel_weight,
                                                active_depth_loss_grad, active_depth_loss_grad_alpha,
                                                depth_loss_scalar_, depth_loss_partials_, metric);
                                        } else {
                                            geometry.depth(
                                                rendered_depth, rendered_alpha, target_depth, depth_pixel_weight,
                                                active_depth_loss_grad, active_depth_loss_grad_alpha,
                                                depth_loss_scalar_, depth_loss_partials_,
                                                {.weight = depth_weight_now,
                                                 .gradient_weight = late_anchor_only ? 0.0f : kDepthLossGradientTermWeight,
                                                 .prior_quantization_step = depth_prior_qstep,
                                                 .anchor = depth_anchor,
                                                 .ray_grid = ray_grid ? &*ray_grid : nullptr,
                                                 .confidence = depth_confidence,
                                                 .wrap_horizontal = depth_wrap_x && geometry.depth_confidence});
                                        }

                                        tile_loss = tile_loss + depth_loss_scalar_;
                                        // Rendered against an external depth target, the loss changes along the
                                        // ray-depth coordinate: this step leaves the coordinate alone.
                                        if (depth_weight_now > 0.0f)
                                            strategy_->get_optimizer().skip_ray_depth_step();
                                    }
                                } else {
                                    LOG_WARN("Skipping depth loss for '{}': rendered depth shape and target depth shape differ",
                                             cam->image_name());
                                }
                            }
                        }

                        if ((run_fastgs_gaussian_backward || run_gut_gaussian_backward) &&
                            normal_supervision_started &&
                            step_params.normal_loss_weight > 0.0f &&
                            output.normal.is_valid() &&
                            output.normal.numel() > 0 &&
                            output.alpha.is_valid() &&
                            output.alpha.numel() > 0) {
                            LFS_VRAM_SCOPE("train.normal_loss");
                            LOG_VRAM_DIFF("train.normal_loss");

                            lfs::core::Tensor target_normal;
                            bool normal_own_size = false;
                            bool normal_from_lidar = false;
                            if (lidar_normals_projected && lidar_normal_buffer_.is_valid() &&
                                lidar_normal_buffer_.numel() > 0) {
                                target_normal = lidar_normal_buffer_;
                                normal_from_lidar = true;
                            } else if (normal_prior_usable_ && pipelined_normal_.is_valid() &&
                                       pipelined_normal_.numel() > 0) {
                                target_normal = pipelined_normal_;
                                normal_own_size = pipelined_normal_own_size_;
                            } else if (normal_prior_usable_ && !pipelined_normal_failed_ && cam->has_normal()) {
                                target_normal = cam->read_normal_prior(
                                    params_.dataset.resize_factor,
                                    params_.dataset.max_width,
                                    lfs::core::Camera::NormalPriorDecode{
                                        normal_prior_srgb_,
                                        normal_prior_flip_yz_,
                                        normal_prior_world_space_,
                                        normal_prior_world_rotation_});
                            }

                            if (target_normal.is_valid() && target_normal.numel() > 0) {
                                if (fit && !normal_from_lidar)
                                    target_normal = fit->follow(target_normal.gpu().contiguous(), true);
                                lfs::core::Tensor rendered_normal = output.normal;
                                if (!rendered_normal.is_contiguous()) {
                                    rendered_normal = rendered_normal.contiguous();
                                }

                                lfs::core::Tensor rendered_alpha = output.alpha;
                                if (rendered_alpha.ndim() == 3 && rendered_alpha.shape()[0] == 1) {
                                    rendered_alpha = rendered_alpha.squeeze(0);
                                }
                                if (!rendered_alpha.is_contiguous()) {
                                    rendered_alpha = rendered_alpha.contiguous();
                                }

                                const lfs::core::TensorExecutionTarget normal_stream = lfs::core::TensorExecutionTarget::current();
                                rendered_normal.sync_to_stream(normal_stream);
                                rendered_alpha.sync_to_stream(normal_stream);
                                target_normal.sync_to_stream(normal_stream);
                                const int render_h = static_cast<int>(rendered_normal.shape()[1]);
                                const int render_w = static_cast<int>(rendered_normal.shape()[2]);

                                if (!normal_from_lidar && target_normal.ndim() == 3) {
                                    const RenderWindow window{
                                        .full_width = coarse_active ? render_w : cam->image_width(),
                                        .full_height = coarse_active ? render_h : cam->image_height(),
                                        .x0 = tx,
                                        .y0 = ty,
                                        .width = render_w,
                                        .height = render_h,
                                    };
                                    target_normal = fit_prior_to_window(
                                        std::move(target_normal), normal_own_size,
                                        pipelined_prior_target_height_, pipelined_prior_target_width_, window);
                                }

                                const bool normal_shape_matches =
                                    target_normal.is_valid() &&
                                    target_normal.ndim() == 3 &&
                                    target_normal.shape()[0] == 3 &&
                                    target_normal.shape()[1] == rendered_normal.shape()[1] &&
                                    target_normal.shape()[2] == rendered_normal.shape()[2];

                                if (normal_shape_matches) {
                                    if (!target_normal.is_contiguous()) {
                                        target_normal = target_normal.contiguous();
                                    }
                                    const size_t num_normal_pixels =
                                        static_cast<size_t>(render_h) * static_cast<size_t>(render_w);
                                    const size_t normal_partials =
                                        lfs::training::kernels::normal_loss_partial_count(num_normal_pixels);

                                    if (!normal_loss_scalar_.is_valid()) {
                                        normal_loss_scalar_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::GPU);
                                    }
                                    normal_loss_scalar_.set_stream(normal_stream);
                                    ensure_normal_loss_grad(rendered_normal.shape(), normal_stream);
                                    if (!normal_loss_partials_.is_valid() ||
                                        normal_loss_partials_.shape()[0] != normal_partials) {
                                        normal_loss_partials_ = lfs::core::Tensor::empty({normal_partials}, lfs::core::Device::GPU);
                                    }
                                    normal_loss_partials_.set_stream(normal_stream);

                                    const lfs::core::Tensor normal_pixel_weight =
                                        normal_weight_on_stream(normal_stream);
                                    lfs::core::Tensor normal_confidence;
                                    if (normal_from_lidar && lidar_normal_conf_buffer_.is_valid() &&
                                        lidar_normal_conf_buffer_.numel() == num_normal_pixels)
                                        normal_confidence = lidar_normal_conf_buffer_;
                                    if (normal_from_lidar && normal_prior_usable_ &&
                                        lidar_priors_->ops().mono_normal_alignment && lidar_priors_->ops().fuse_mono_normals &&
                                        pipelined_normal_.is_valid() && pipelined_normal_.numel() > 0) {
                                        lfs::core::Tensor mn = pipelined_normal_;
                                        if (mn.device() != lfs::core::Device::GPU)
                                            mn = mn.gpu();
                                        if (!mn.is_contiguous())
                                            mn = mn.contiguous();
                                        if (fit)
                                            mn = fit->follow(mn, true);
                                        const int full_h = cam->image_height();
                                        const int full_w = cam->image_width();
                                        if (mn.ndim() == 3 && mn.shape()[0] == 3) {
                                            if (pipelined_normal_own_size_) {
                                                mn = lfs::core::fit_image_prior(
                                                    mn, pipelined_prior_target_height_,
                                                    pipelined_prior_target_width_, full_h, full_w, /*normal=*/true);
                                            } else if (mn.shape()[1] != static_cast<size_t>(full_h) ||
                                                       mn.shape()[2] != static_cast<size_t>(full_w)) {
                                                mn = lfs::core::fit_image_prior(
                                                    mn, static_cast<int>(mn.shape()[1]),
                                                    static_cast<int>(mn.shape()[2]), full_h, full_w, /*normal=*/true);
                                            }
                                            if ((tx != 0 || ty != 0 || render_h != full_h || render_w != full_w) &&
                                                tx >= 0 && ty >= 0 &&
                                                ty + render_h <= full_h && tx + render_w <= full_w) {
                                                mn = mn.slice(1, ty, ty + render_h)
                                                         .slice(2, tx, tx + render_w)
                                                         .contiguous();
                                            }
                                            if (mn.shape()[1] == static_cast<size_t>(render_h) &&
                                                mn.shape()[2] == static_cast<size_t>(render_w)) {
                                                const lfs::gpu_ops::LidarMonoNormal fusion{};
                                                if (!lidar_mono_normals_aligned_.has_value()) {
                                                    const auto [mean_cos, n_samples] =
                                                        lidar_priors_->ops().mono_normal_alignment(
                                                            target_normal, mn, normal_pixel_weight, fusion.min_prior_norm);
                                                    if (n_samples >= 64) {
                                                        const bool ok = mean_cos >= fusion.min_alignment_cos;
                                                        lidar_mono_normals_aligned_ = ok;
                                                        LOG_INFO("LiDAR + monocular normal alignment check: mean_cos={:.3f} "
                                                                 "over {} samples -> {}",
                                                                 mean_cos, n_samples,
                                                                 ok ? "enabled" : "disabled (convention mismatch)");
                                                    }
                                                }
                                                if (lidar_mono_normals_aligned_.value_or(false)) {
                                                    const auto& mono_depth_tile = get_mono_depth_tile(
                                                        render_h, render_w, tx, ty);
                                                    const lfs::core::TensorShape weight_shape{
                                                        static_cast<size_t>(render_h), static_cast<size_t>(render_w)};
                                                    active_fused_normal = lidar_priors_->borrow_scratch(
                                                        3 * num_normal_pixels, target_normal.shape());
                                                    active_fused_normal_weight =
                                                        lidar_priors_->borrow_scratch(6 * num_normal_pixels, weight_shape);
                                                    const bool borrowed = active_fused_normal.is_valid() &&
                                                                          active_fused_normal_weight.is_valid();
                                                    auto& fused_normal = borrowed ? active_fused_normal : lidar_fused_normal_buffer_;
                                                    auto& fused_weight = borrowed ? active_fused_normal_weight : lidar_fused_normal_weight_;
                                                    lidar_priors_->ops().fuse_mono_normals(
                                                        target_normal, normal_confidence, mn, mono_depth_tile,
                                                        normal_pixel_weight, fused_normal, fused_weight, fusion);
                                                    target_normal = fused_normal;
                                                    normal_confidence = fused_weight;
                                                }
                                            }
                                        }
                                    }
                                    const float normal_weight_now = [&]() {
                                        if (!lidar_priors_active_)
                                            return step_params.normal_loss_weight;
                                        const int total_iters = std::max(1, step_params.resolved_total_iterations());
                                        const int normal_end = std::max(
                                            1, static_cast<int>(step_params.normal_end_fraction * static_cast<float>(total_iters)));
                                        if (iter >= normal_end)
                                            return 0.0f;
                                        const float progress =
                                            std::min(static_cast<float>(iter) / static_cast<float>(normal_end), 1.0f);
                                        // Stride-4 active steps use 2x weight with smooth cosine fade to 0.
                                        return step_params.normal_loss_weight * 2.0f *
                                               0.5f * (1.0f + std::cos(3.14159265f * progress));
                                    }();
                                    lfs::core::pin_operands(
                                        {&rendered_normal, &rendered_alpha, &target_normal, &normal_confidence});
                                    if (normal_confidence.is_valid() && training_ops_->geometry->normal_confident)
                                        training_ops_->geometry->normal_confident(
                                            rendered_normal, rendered_alpha, target_normal, normal_pixel_weight,
                                            normal_confidence, active_normal_loss_grad, normal_loss_scalar_,
                                            normal_loss_partials_, normal_weight_now);
                                    else
                                        training_ops_->geometry->normal(
                                            rendered_normal, rendered_alpha, target_normal, normal_pixel_weight,
                                            active_normal_loss_grad, normal_loss_scalar_, normal_loss_partials_,
                                            normal_weight_now);

                                    const float normal_prior_depth_weight_now = [&]() {
                                        if (step_params.normal_prior_depth_weight < 0.0f) {
                                            // When calibrated metric Huber LiDAR depth supervision is active,
                                            // direct metric depth already anchors depth geometry without
                                            // finite-difference normal-to-depth kicks that conflict with fine RGB.
                                            // For SfM and legacy LiDAR, follow full normal_weight_now.
                                            return (lidar_priors_active_ && step_params.lidar_depth_weight > 0.0f)
                                                       ? 0.0f
                                                       : normal_weight_now;
                                        }
                                        if (step_params.normal_prior_depth_weight == 0.0f)
                                            return 0.0f;
                                        if (!lidar_priors_active_)
                                            return step_params.normal_prior_depth_weight;
                                        if (step_params.normal_loss_weight <= 0.0f)
                                            return 0.0f;
                                        return normal_weight_now *
                                               (step_params.normal_prior_depth_weight / step_params.normal_loss_weight);
                                    }();
                                    if (normal_prior_depth_weight_now > 0.0f &&
                                        output.depth.is_valid() &&
                                        output.depth.numel() > 0 &&
                                        cam->camera_width() > 0 && cam->camera_height() > 0 &&
                                        (gsplat_saved_.camera_rays.is_valid() || (cam->focal_x() > 0.0f && cam->focal_y() > 0.0f))) {
                                        lfs::core::Tensor rendered_depth = output.depth;
                                        if (rendered_depth.ndim() == 3 && rendered_depth.shape()[0] == 1) {
                                            rendered_depth = rendered_depth.squeeze(0);
                                        }
                                        if (!rendered_depth.is_contiguous()) {
                                            rendered_depth = rendered_depth.contiguous();
                                        }
                                        const bool prior_depth_shapes_match =
                                            rendered_depth.ndim() == 2 &&
                                            rendered_alpha.ndim() == 2 &&
                                            rendered_depth.shape()[0] == rendered_normal.shape()[1] &&
                                            rendered_depth.shape()[1] == rendered_normal.shape()[2] &&
                                            rendered_alpha.shape()[0] == rendered_normal.shape()[1] &&
                                            rendered_alpha.shape()[1] == rendered_normal.shape()[2];
                                        if (prior_depth_shapes_match) {
                                            ensure_depth_grad_buffers(
                                                rendered_depth, normal_stream, !depth_grad_buffers_active);

                                            const size_t prior_depth_partials =
                                                lfs::training::kernels::normal_consistency_partial_count(num_normal_pixels);
                                            if (!normal_prior_depth_scalar_.is_valid()) {
                                                normal_prior_depth_scalar_ =
                                                    lfs::core::Tensor::zeros({1}, lfs::core::Device::GPU);
                                            }
                                            normal_prior_depth_scalar_.set_stream(normal_stream);
                                            if (!normal_consistency_partials_.is_valid() ||
                                                normal_consistency_partials_.shape()[0] != prior_depth_partials) {
                                                normal_consistency_partials_ =
                                                    lfs::core::Tensor::empty({prior_depth_partials}, lfs::core::Device::GPU);
                                            }
                                            normal_consistency_partials_.set_stream(normal_stream);

                                            const auto [fx, fy, cx, cy] = render_intrinsics(tx, ty);
                                            const lfs::gpu_ops::GeometryCamera prior_camera{
                                                fx, fy, cx, cy,
                                                gsplat_frame ? gsplat_saved_.camera_rays : fastgs_lens_rays(),
                                                gsplat_frame && gsplat_saved_.equirectangular && tx == 0 &&
                                                    render_w == render_full_width};
                                            lfs::core::pin_operands(
                                                {&target_normal, &rendered_depth, &rendered_alpha, &prior_camera.rays});
                                            if (normal_confidence.is_valid() && training_ops_->geometry->prior_depth_confident)
                                                training_ops_->geometry->prior_depth_confident(
                                                    target_normal, rendered_depth, rendered_alpha, normal_pixel_weight,
                                                    normal_confidence, active_depth_loss_grad, active_depth_loss_grad_alpha,
                                                    normal_prior_depth_scalar_, normal_consistency_partials_, prior_camera,
                                                    normal_prior_depth_weight_now);
                                            else
                                                training_ops_->geometry->prior_depth(
                                                    target_normal, rendered_depth, rendered_alpha, normal_pixel_weight,
                                                    active_depth_loss_grad, active_depth_loss_grad_alpha,
                                                    normal_prior_depth_scalar_, normal_consistency_partials_, prior_camera,
                                                    normal_prior_depth_weight_now);
                                            tile_loss = tile_loss + normal_prior_depth_scalar_;
                                            if (normal_prior_depth_weight_now > 0.0f)
                                                strategy_->get_optimizer().skip_ray_depth_step();
                                        }
                                    }

                                    tile_grad_normal = active_normal_loss_grad;
                                    tile_loss = tile_loss + normal_loss_scalar_;
                                } else {
                                    LOG_WARN("Skipping normal loss for '{}': rendered normal shape and target normal shape differ",
                                             cam->image_name());
                                }
                            }
                        }

                        if ((run_fastgs_gaussian_backward || run_gut_gaussian_backward) &&
                            normal_supervision_started &&
                            step_params.normal_consistency_weight > 0.0f &&
                            output.normal.is_valid() &&
                            output.normal.numel() > 0 &&
                            output.depth.is_valid() &&
                            output.depth.numel() > 0 &&
                            output.alpha.is_valid() &&
                            output.alpha.numel() > 0) {
                            LFS_VRAM_SCOPE("train.normal_consistency_loss");
                            LOG_VRAM_DIFF("train.normal_consistency_loss");

                            lfs::core::Tensor rendered_normal = output.normal;
                            if (!rendered_normal.is_contiguous()) {
                                rendered_normal = rendered_normal.contiguous();
                            }
                            lfs::core::Tensor rendered_depth = output.depth;
                            if (rendered_depth.ndim() == 3 && rendered_depth.shape()[0] == 1) {
                                rendered_depth = rendered_depth.squeeze(0);
                            }
                            if (!rendered_depth.is_contiguous()) {
                                rendered_depth = rendered_depth.contiguous();
                            }
                            lfs::core::Tensor rendered_alpha = output.alpha;
                            if (rendered_alpha.ndim() == 3 && rendered_alpha.shape()[0] == 1) {
                                rendered_alpha = rendered_alpha.squeeze(0);
                            }
                            if (!rendered_alpha.is_contiguous()) {
                                rendered_alpha = rendered_alpha.contiguous();
                            }

                            const int render_h = static_cast<int>(rendered_normal.shape()[1]);
                            const int render_w = static_cast<int>(rendered_normal.shape()[2]);
                            const bool consistency_shapes_match =
                                rendered_normal.ndim() == 3 &&
                                rendered_normal.shape()[0] == 3 &&
                                rendered_depth.ndim() == 2 &&
                                rendered_alpha.ndim() == 2 &&
                                rendered_depth.shape()[0] == rendered_normal.shape()[1] &&
                                rendered_depth.shape()[1] == rendered_normal.shape()[2] &&
                                rendered_alpha.shape()[0] == rendered_normal.shape()[1] &&
                                rendered_alpha.shape()[1] == rendered_normal.shape()[2] &&
                                cam->camera_width() > 0 && cam->camera_height() > 0 &&
                                (gsplat_saved_.camera_rays.is_valid() || (cam->focal_x() > 0.0f && cam->focal_y() > 0.0f));

                            if (consistency_shapes_match) {
                                const lfs::core::TensorExecutionTarget consistency_stream = lfs::core::TensorExecutionTarget::current();
                                rendered_normal.sync_to_stream(consistency_stream);
                                rendered_depth.sync_to_stream(consistency_stream);
                                rendered_alpha.sync_to_stream(consistency_stream);

                                if (!tile_grad_normal.is_valid()) {
                                    ensure_normal_loss_grad(rendered_normal.shape(), consistency_stream);
                                    active_normal_loss_grad.zero_();
                                    tile_grad_normal = active_normal_loss_grad;
                                }
                                ensure_depth_grad_buffers(
                                    rendered_depth, consistency_stream, !depth_grad_buffers_active);

                                const size_t num_consistency_pixels =
                                    static_cast<size_t>(render_h) * static_cast<size_t>(render_w);
                                const size_t consistency_partials =
                                    lfs::training::kernels::normal_consistency_partial_count(num_consistency_pixels);
                                if (!normal_consistency_scalar_.is_valid()) {
                                    normal_consistency_scalar_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::GPU);
                                }
                                normal_consistency_scalar_.set_stream(consistency_stream);
                                if (!normal_consistency_partials_.is_valid() ||
                                    normal_consistency_partials_.shape()[0] != consistency_partials) {
                                    normal_consistency_partials_ = lfs::core::Tensor::empty({consistency_partials}, lfs::core::Device::GPU);
                                }
                                normal_consistency_partials_.set_stream(consistency_stream);

                                const auto [fx, fy, cx, cy] = render_intrinsics(tx, ty);
                                const lfs::gpu_ops::GeometryCamera consistency_camera{
                                    fx, fy, cx, cy,
                                    gsplat_frame ? gsplat_saved_.camera_rays : fastgs_lens_rays(),
                                    gsplat_frame && gsplat_saved_.equirectangular && tx == 0 &&
                                        render_w == render_full_width};
                                lfs::core::pin_operands(
                                    {&rendered_normal, &rendered_depth, &rendered_alpha, &tile_grad_normal,
                                     &consistency_camera.rays});
                                training_ops_->geometry->consistency(
                                    rendered_normal, rendered_depth, rendered_alpha,
                                    normal_weight_on_stream(consistency_stream),
                                    tile_grad_normal, active_depth_loss_grad, active_depth_loss_grad_alpha,
                                    normal_consistency_scalar_, normal_consistency_partials_,
                                    consistency_camera, step_params.normal_consistency_weight);

                                tile_loss = tile_loss + normal_consistency_scalar_;
                            }
                        }

                        merge_depth_grad_buffers();

                        // 2) Extract error map from workspace's ssim_map
                        lfs::core::Tensor saved_mask_for_error;
                        if (use_pixel_error_densification) {
                            LFS_VRAM_SCOPE("train.densification_error_map");
                            LOG_VRAM_DIFF("train.densification_error_map");
                            // All sibling faces use the same workspace, linear error and
                            // normalization even when the shared blur radius goes to zero.
                            const bool blur_tolerant = view_lens || blur_sigma_ > 0.0f;
                            const bool square_error = !view_lens && blur_tolerant;
                            if (use_photometric_densify_map) {
                                const bool want_cs =
                                    step_params.densify_error_map ==
                                    lfs::core::param::DensifyErrorMap::SsimCs;
                                const lfs::core::Tensor densify_src =
                                    want_cs && photo_saved_.cs_map.is_valid() ? photo_saved_.cs_map : photo_saved_.ssim_map;
                                LFS_ASSERT_MSG(densify_src.is_valid(),
                                               "Photometric loss did not populate the requested densification map");
                                if (densify_src.shape()[0] == 1 && densify_src.shape()[1] == 1 &&
                                    densify_src.is_contiguous()) {
                                    const size_t H = densify_src.shape()[2];
                                    const size_t W = densify_src.shape()[3];
                                    tile_error_map = densify_src.reshape({static_cast<int>(H), static_cast<int>(W)});
                                    training_ops_->photometric->map_to_error(densify_src, tile_error_map);
                                    if (square_error)
                                        tile_error_map.mul_(tile_error_map);
                                } else {
                                    const size_t H = densify_src.shape()[2];
                                    const size_t W = densify_src.shape()[3];
                                    if (!densification_error_map_.is_valid() ||
                                        densification_error_map_.shape()[0] != H ||
                                        densification_error_map_.shape()[1] != W) {
                                        densification_error_map_ = core::Tensor::empty(
                                            {static_cast<size_t>(H), static_cast<size_t>(W)},
                                            core::Device::GPU);
                                    }
                                    training_ops_->photometric->map_to_error(densify_src, densification_error_map_);
                                    if (square_error)
                                        densification_error_map_.mul_(densification_error_map_);
                                    tile_error_map = densification_error_map_;
                                }
                            } else if (use_ssim_error) {
                                // lambda_dssim == 0 but error-priority densification still needs SSIM error
                                lfs::core::Tensor pred_chw = corrected_image;
                                lfs::core::Tensor gt_chw = gt_tile;
                                if (pred_chw.ndim() == 3 && pred_chw.shape()[2] == 3 &&
                                    gt_chw.ndim() == 3 && gt_chw.shape()[2] == 3) {
                                    pred_chw = pred_chw.permute({2, 0, 1}).contiguous();
                                    gt_chw = gt_chw.permute({2, 0, 1}).contiguous();
                                }
                                const bool use_cs = step_params.densify_error_map ==
                                                    lfs::core::param::DensifyErrorMap::SsimCs;
                                training_ops_->photometric->error_map(
                                    photo_saved_, pred_chw, gt_chw, densification_error_map_, use_cs);
                                tile_error_map = densification_error_map_;
                            } else {
                                const auto pred_for_error =
                                    corrected_image.dtype() == lfs::core::DataType::Float16
                                        ? corrected_image.to(lfs::core::DataType::Float32)
                                        : corrected_image;
                                const auto gt_for_error = gt_tile.dtype() == lfs::core::DataType::UInt8
                                                              ? gt_tile.to(lfs::core::DataType::Float32) / 255.0f
                                                              : gt_tile;
                                const lfs::core::Tensor abs_diff = (pred_for_error - gt_for_error).abs();
                                if (abs_diff.ndim() == 3 && abs_diff.shape()[0] == 3) {
                                    tile_error_map = abs_diff.mean({0}, false);
                                } else if (abs_diff.ndim() == 3 && abs_diff.shape()[2] == 3) {
                                    tile_error_map = abs_diff.mean({2}, false);
                                } else {
                                    tile_error_map = abs_diff;
                                }
                                tile_error_map = tile_error_map.contiguous();
                            }

                            const bool three_class_mask =
                                step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore;
                            if (use_mask && mask_tile.is_valid() &&
                                (three_class_mask ||
                                 step_params.mask_mode == lfs::core::param::MaskMode::Segment ||
                                 step_params.mask_mode == lfs::core::param::MaskMode::Ignore)) {
                                const bool byte_mask =
                                    mask_tile.dtype() == lfs::core::DataType::UInt8 ||
                                    mask_tile.dtype() == lfs::core::DataType::Bool;
                                // Later readers of the float mask: the hole boosts, the split-view support, and
                                // the contrast and Haar terms when they have no photometric weight.
                                const bool needs_float_mask =
                                    view_lens || lidar_solid_labels_valid || sfm_seal_labels_valid ||
                                    !photometric_terms_weight.is_valid() ||
                                    photometric_terms_weight.numel() != tile_error_map.numel();
                                const bool zero_in_place =
                                    !needs_float_mask && (byte_mask || three_class_mask) &&
                                    (byte_mask || mask_tile.dtype() == lfs::core::DataType::Float32) &&
                                    mask_tile.device() == lfs::core::Device::GPU && mask_tile.is_contiguous() &&
                                    mask_tile.numel() == tile_error_map.numel() &&
                                    tile_error_map.ndim() == 2 && tile_error_map.is_contiguous() &&
                                    tile_error_map.dtype() == lfs::core::DataType::Float32 &&
                                    mask_tile.ndim() >= 2 &&
                                    mask_tile.shape()[mask_tile.ndim() - 1] == tile_error_map.shape()[1];
                                if (zero_in_place) {
                                    losses::zero_where_unweighted(
                                        tile_error_map, mask_tile.ndim() == 2 ? mask_tile : mask_tile.squeeze(0),
                                        three_class_mask);
                                } else {
                                    if (three_class_mask) {
                                        // The pipelined loader returns normalized Float32 masks;
                                        // Camera masks retain their raw UInt8 band levels.
                                        const float keep_min =
                                            byte_mask ? 250.0f : lfs::training::kernels::kMaskKeepMin;
                                        saved_mask_for_error =
                                            mask_tile.gt(keep_min).to(lfs::core::DataType::Float32);
                                    } else {
                                        saved_mask_for_error =
                                            byte_mask ? mask_tile.gt(0.0f).to(lfs::core::DataType::Float32)
                                                      : mask_tile;
                                    }
                                    tile_error_map.mul_(saved_mask_for_error);
                                }
                            }
                        }

                        // Growth credit follows the ROI pixel weights, so splats grow where the crop
                        // box is seen, including the background behind it, not where pixels are ignored.
                        if (tile_error_map.is_valid() && roi_weight.is_valid() &&
                            tile_error_map.numel() == roi_weight.numel()) {
                            if (roi_weight.dtype() == core::DataType::UInt8) {
                                losses::zero_where_unweighted(tile_error_map, roi_weight, /*segment_and_ignore=*/false);
                            } else {
                                tile_error_map.mul_(roi_weight.reshape(tile_error_map.shape()));
                            }
                        }

                        if (tile_error_map.is_valid() && params_.optimization.densify_structure_weight > 0.0f) {
                            const auto structure_map = (fit || view_lens) ? corrected_structure : get_thin_structure_map(cam->uid(), stable_gt, params_.optimization.densify_structure_weight, use_mask && params_.optimization.mask_mode != lfs::core::param::MaskMode::AlphaConsistent ? mask_tile : lfs::core::Tensor{});
                            kernels::structure_densification_weight(tile_error_map, structure_map,
                                                                    params_.optimization.densify_structure_weight);
                        }

                        const auto solid_hole_error =
                            training_ops_->lidar ? training_ops_->lidar->solid_hole_error : nullptr;
                        const lfs::core::Tensor boost_roi_weight =
                            roi_weight.is_valid() && (lidar_solid_labels_valid || sfm_seal_labels_valid) ? float_roi()
                                                                                                         : lfs::core::Tensor{};
                        if (solid_hole_error && tile_error_map.is_valid() && lidar_solid_labels_valid &&
                            step_params.lidar_solid_field && step_params.lidar_solid_opacity > 0.0f &&
                            output.alpha.is_valid()) {
                            const auto& active_boost_depth =
                                lidar_seal_depth_buffer_.is_valid() ? lidar_seal_depth_buffer_ : lidar_solid_depth_buffer_;
                            if (active_boost_depth.is_valid() && active_boost_depth.numel() == tile_error_map.numel()) {
                                solid_hole_error(output.alpha, active_boost_depth, lidar_fg_mask_, saved_mask_for_error,
                                                 boost_roi_weight, tile_error_map, /*gain=*/0.60f);
                            }
                        } else if (solid_hole_error && tile_error_map.is_valid() && sfm_seal_labels_valid &&
                                   output.alpha.is_valid() && sfm_seal_depth_buffer_.is_valid() &&
                                   sfm_seal_depth_buffer_.numel() == tile_error_map.numel()) {
                            solid_hole_error(output.alpha, sfm_seal_depth_buffer_, sfm_fg_seal_mask_, saved_mask_for_error,
                                             boost_roi_weight, tile_error_map, /*gain=*/0.50f);
                        }

                        if (training_ops_->structure->contrast_deficit &&
                            tile_error_map.is_valid() && core::param::is_mrnf_strategy(step_params.strategy) &&
                            !(blur_sigma_ > 0.0f) && corrected_image.is_valid() && gt_tile.is_valid()) {
                            const lfs::core::Tensor& contrast_mask =
                                photometric_terms_weight.is_valid() &&
                                        photometric_terms_weight.numel() == tile_error_map.numel()
                                    ? photometric_terms_weight
                                    : saved_mask_for_error;
                            training_ops_->structure->contrast_deficit(
                                corrected_image, gt_tile, contrast_mask, tile_error_map, 0.5f);
                        }

                        core::Tensor owned_support;
                        if (view_lens) {
                            owned_support = face.measure * roi_weight;
                            if (saved_mask_for_error.is_valid())
                                owned_support.mul_(saved_mask_for_error);
                            // ROI and user masks were already applied above.
                            if (tile_error_map.is_valid())
                                tile_error_map.mul_(face.measure);
                        }
                        if (tile_error_map.is_valid() && core::param::is_mrnf_strategy(step_params.strategy) &&
                            (view_lens || !(blur_sigma_ > 0.0f))) {
                            LFS_VRAM_SCOPE("train.densification_error_map");
                            LOG_VRAM_DIFF("train.densification_error_map.normalize");
                            const auto map_mean = view_lens ? owned_error_mean(tile_error_map, owned_support) : tile_error_map.mean();
                            lfs::core::pin_operands({&tile_error_map, &map_mean});
                            training_ops_->training_image->normalize_scalar(tile_error_map, map_mean, 1e-6f);
                        }

                        if (live_vram_profiler_enabled()) {
                            if (params_.optimization.raster_backend() !=
                                lfs::core::param::RasterBackendId::ThreeDGUT) {
                                training_ops_->fast->record_vram(
                                    fast_saved_, output.image, output.alpha,
                                    run_fastgs_gaussian_backward,
                                    static_cast<std::size_t>(strategy_->get_model().size()));
                                record_vram_tensor("train.inputs", "gt_tile", gt_tile);
                                record_vram_tensor("train.inputs", "background_tile", bg_tile);
                            } else if (gsplat_frame) {
                                training_ops_->gsplat->record_vram(
                                    gsplat_saved_, output.image, output.alpha, gt_tile, bg_tile, tile_error_map);
                            }
                            record_vram_tensor("train.losses", "tile_loss", tile_loss);
                            record_vram_tensor("train.losses", "tile_grad_corrected", tile_grad);
                            record_vram_tensor("train.losses", "tile_grad_raw", tile_grad_raw);
                            record_vram_tensor("train.losses", "tile_grad_alpha", tile_grad_alpha);
                            record_vram_tensor("train.losses", "densification_error_map.live", tile_error_map);
                            {
                                const auto loss_ws =
                                    training_ops_->photometric->workspace_bytes(photo_saved_);
                                record_vram_current("train.losses", "loss_workspace_arena",
                                                    loss_ws.allocated);
                                auto& profiler = lfs::diagnostics::VramProfiler::instance();
                                profiler.setGauge("vram.audit.loss_workspace.required_bytes",
                                                  static_cast<double>(loss_ws.required));
                                profiler.setGauge("vram.audit.loss_workspace.allocated_bytes",
                                                  static_cast<double>(loss_ws.allocated));
                                if (PerfBenchCollector::enabled()) {
                                    PerfBenchCollector::instance().set_loss_workspace_bytes(
                                        loss_ws.required, loss_ws.allocated);
                                }
                            }
                            record_vram_current("train.losses", "densification_ssim.workspace",
                                                training_ops_->photometric->workspace_bytes(photo_saved_).error_map);
                            record_vram_tensor("train.losses", "densification_error_map.buffer", densification_error_map_);
                            record_vram_tensor("train.losses", "edge_map_buffer", edge_map_buffer_);
                        }

                        loss_tensor_gpu = loss_tensor_gpu + tile_loss;
                        tiles_processed++;
                        lfs::core::pop_gpu_range();

                        // Where the sample falls outside the photograph the target is the render itself: no
                        // gradient there, neither for the appearance models nor for the splats.
                        if (fit)
                            fit->clear_outside(tile_grad);

                        // The appearance backward only needs its inputs; dropping the corrected image and each
                        // consumed input keeps one fewer full-resolution image live per stage.
                        corrected_image = {};
                        lfs::core::Tensor raster_grad = tile_grad;
                        lfs::core::Tensor precomputed_raw_grad;
                        if (tile_grad_raw.is_valid() && tile_grad_raw.numel() > 0) {
                            precomputed_raw_grad = tile_grad_raw;
                            if (precomputed_raw_grad.ndim() == 4 && precomputed_raw_grad.shape()[0] == 1) {
                                precomputed_raw_grad = precomputed_raw_grad.squeeze(0);
                            }
                            if (precomputed_raw_grad.shape() != output.image.shape()) {
                                precomputed_raw_grad = {};
                            }
                        }
                        bool raw_gradient_fused = false;
                        if (exposure_correction) {
                            if (grid_active_this_iter && ppisp_on) {
                                lfs::core::push_gpu_range("ppisp_bilateral_grid_backward");
                                LFS_VRAM_SCOPE("train.bilateral_grid.backward");
                                LOG_VRAM_DIFF("train.bilateral_grid.backward");
                                bilateral_grid_->backward_after_ppisp_in_place(
                                    output.image, raster_grad, ppisp_->frame_parameters(cam->camera_id(), ppisp_uid),
                                    cam->photograph_uid(), coordinates, appearance_gate);
                                lfs::core::pop_gpu_range();

                                lfs::core::push_gpu_range("ppisp_backward");
                                LFS_VRAM_SCOPE("train.ppisp.backward");
                                LOG_VRAM_DIFF("train.ppisp.backward");
                                ppisp_->backward_in_place(
                                    output.image, raster_grad, cam->camera_id(), ppisp_uid,
                                    appearance_gate, precomputed_raw_grad);
                                if (precomputed_raw_grad.is_valid())
                                    raw_gradient_fused = true;
                                if (ppisp_frozen) {
                                    ppisp_->zero_grad();
                                }
                                lfs::core::pop_gpu_range();
                            } else if (grid_active_this_iter) {
                                lfs::core::push_gpu_range("bilateral_grid_backward");
                                LFS_VRAM_SCOPE("train.bilateral_grid.backward");
                                LOG_VRAM_DIFF("train.bilateral_grid.backward");
                                bilateral_grid_->backward_in_place(
                                    output.image, raster_grad, cam->photograph_uid(), coordinates,
                                    appearance_gate, precomputed_raw_grad);
                                if (precomputed_raw_grad.is_valid())
                                    raw_gradient_fused = true;
                                lfs::core::pop_gpu_range();
                            } else if (ppisp_on) {
                                lfs::core::push_gpu_range("ppisp_backward");
                                LFS_VRAM_SCOPE("train.ppisp.backward");
                                LOG_VRAM_DIFF("train.ppisp.backward");
                                ppisp_->backward_in_place(
                                    output.image, raster_grad, cam->camera_id(), ppisp_uid,
                                    appearance_gate, precomputed_raw_grad);
                                if (precomputed_raw_grad.is_valid())
                                    raw_gradient_fused = true;
                                if (ppisp_frozen) {
                                    ppisp_->zero_grad();
                                }
                                lfs::core::pop_gpu_range();
                            }
                        } else {
                            if (ppisp_on) {
                                lfs::core::push_gpu_range("ppisp_backward");
                                LFS_VRAM_SCOPE("train.ppisp.backward");
                                LOG_VRAM_DIFF("train.ppisp.backward");
                                const lfs::core::Tensor ppisp_in =
                                    grid_on ? bilateral_grid_->apply(output.image, cam->photograph_uid(), coordinates,
                                                                     lfs::core::DataType::Float16)
                                            : output.image;
                                const lfs::core::Tensor ppisp_add_grad =
                                    grid_on ? lfs::core::Tensor{} : precomputed_raw_grad;
                                ppisp_->backward_in_place(
                                    ppisp_in, raster_grad, cam->camera_id(), ppisp_uid,
                                    appearance_gate, ppisp_add_grad);
                                if (ppisp_add_grad.is_valid())
                                    raw_gradient_fused = true;
                                if (ppisp_frozen) {
                                    ppisp_->zero_grad();
                                }
                                lfs::core::pop_gpu_range();
                            }

                            if (grid_on) {
                                lfs::core::push_gpu_range("bilateral_grid_backward");
                                LFS_VRAM_SCOPE("train.bilateral_grid.backward");
                                LOG_VRAM_DIFF("train.bilateral_grid.backward");
                                bilateral_grid_->backward_in_place(
                                    output.image, raster_grad, cam->photograph_uid(), coordinates,
                                    appearance_gate, precomputed_raw_grad);
                                if (precomputed_raw_grad.is_valid())
                                    raw_gradient_fused = true;
                                lfs::core::pop_gpu_range();
                            }
                        }

                        lfs::core::Tensor residual_extra_grad;
                        const bool has_raw_gradient = tile_grad_raw.is_valid() && tile_grad_raw.numel() > 0;
                        if (has_raw_gradient && !raw_gradient_fused) {
                            if (precomputed_raw_grad.is_valid() && tile_raw_residual &&
                                training_ops_->structure->measured_gradient_residual) {
                                residual_extra_grad = precomputed_raw_grad;
                            } else {
                                // Summed eagerly in place: a deferred sum materialized inside the rasterizer backward
                                // with snapshot copies of both operands, three full-resolution images at the step peak.
                                if (raster_grad.data_ptr() == tile_grad.data_ptr())
                                    raster_grad = raster_grad.clone();
                                raster_grad.add_(tile_grad_raw);
                            }
                        } else if (!has_raw_gradient && training_ops_->photometric->add_raw_gradient != nullptr) {
                            training_ops_->photometric->add_raw_gradient(photo_saved_, raster_grad);
                        }
                        if (tile_raw_residual) {
                            const auto residual_loss = residual_gradient(
                                *training_ops_->structure, tile_raw_residual->raw, tile_raw_residual->target,
                                tile_raw_residual->pixel_weight, raster_grad,
                                step_params.gradient_loss_weight,
                                gradient_residual_workspace_, tile_raw_residual->measure,
                                residual_extra_grad);
                            loss_tensor_gpu = loss_tensor_gpu + residual_loss;
                            if (reported_image_loss.is_valid())
                                reported_image_loss = reported_image_loss + residual_loss;
                        }
                        // Pure-math 2-octave Haar detail-energy loss on the raw render (decoupled from exposure
                        // correction so PPISP/bilateral grid cannot game local contrast; zero DC gradient keeps
                        // saturated white sky at 255; start step scales with --steps-scaler / autoScaleSteps).
                        const int haar_start_step = std::max<int>(1, static_cast<int>(step_params.iterations / 15));
                        bool haar_applied = false;
                        if (training_ops_->structure->haar_detail &&
                            core::param::is_mrnf_strategy(step_params.strategy) && step_params.gradient_loss_weight > 0.0f &&
                            !(blur_sigma_ > 0.0f) && iter >= haar_start_step &&
                            output.image.is_valid() && gt_tile.is_valid() && raster_grad.is_valid()) {
                            const size_t tile_pixels = output.image.shape()[1] * output.image.shape()[2];
                            const core::Tensor haar_mask =
                                tile_raw_residual
                                    ? tile_raw_residual->pixel_weight
                                    : (photometric_terms_weight.is_valid() &&
                                               photometric_terms_weight.numel() == tile_pixels
                                           ? photometric_terms_weight
                                           : saved_mask_for_error);
                            const core::Tensor haar_measure =
                                tile_raw_residual ? tile_raw_residual->measure : (view_lens ? face.measure : core::Tensor{});
                            const auto haar_loss = training_ops_->structure->haar_detail(
                                output.image, gt_tile, haar_mask, haar_measure, raster_grad, 1.5f,
                                gradient_residual_workspace_);
                            if (haar_loss.is_valid()) {
                                loss_tensor_gpu = loss_tensor_gpu + haar_loss;
                                if (reported_image_loss.is_valid())
                                    reported_image_loss = reported_image_loss + haar_loss;
                                haar_applied = true;
                            }
                        }
                        if (fit && (tile_grad_raw.is_valid() || training_ops_->photometric->add_raw_gradient || tile_raw_residual ||
                                    haar_applied))
                            fit->clear_outside(raster_grad);
                        release_loss_scratch();

                        // raster_grad is dL/d(render) and the render shows the sky through 1 - alpha.
                        // Accumulate here and commit skybox_->step() only after Gaussian optimizer commit succeeds.
                        if (skybox_learns && skybox_ && bg_image.is_valid() && output.alpha.is_valid()) {
                            lfs::core::push_gpu_range("skybox_backward");
                            LFS_VRAM_SCOPE("train.skybox_background.backward");
                            LOG_VRAM_DIFF("train.skybox_background.backward");
                            skybox_->backward(*cam, raster_grad, output.alpha,
                                              skybox_bwd_mask ? &*skybox_bwd_mask : nullptr);
                            skybox_grad_accumulated = true;
                            lfs::core::pop_gpu_range();
                        }

                        if (sfm_seal_labels_valid && skybox_ && skybox_->has_sfm_support() &&
                            iter < static_cast<int>(step_params.stop_refine) &&
                            output.alpha.is_valid() && sfm_seal_depth_buffer_.numel() == output.alpha.numel() &&
                            raster_grad.numel() == 3 * output.alpha.numel() && !in_popspa && !in_sparsification &&
                            (!tile_grad_alpha.is_valid() || tile_grad_alpha.numel() == output.alpha.numel())) {
                            if (!tile_grad_alpha.is_valid())
                                tile_grad_alpha = lfs::core::Tensor::zeros_like(output.alpha);
                            lfs::core::Tensor error;
                            if (tile_error_map.is_valid() && tile_error_map.numel() == output.alpha.numel())
                                error = tile_error_map;
                            const float repeat = skybox_->refinement_weight();
                            const float carve_weight = skybox_->has_sky_prior() ? repeat : 0.0f;
                            lfs::core::Tensor sfm_ray_support;
                            if (view_lens)
                                sfm_ray_support = owned_support;
                            else if (roi_weight.is_valid() && roi_weight.numel() == output.alpha.numel())
                                sfm_ray_support = float_roi();
                            training_ops_->background->sfm_ray_gradients(
                                sfm_seal_depth_buffer_, output.alpha, raster_grad, tile_grad_alpha, error, repeat,
                                sfm_ray_support, carve_weight);
                        }

                        constexpr int kSolidPenaltyStride = 4;
                        if (effective_bg_mode(step_params) == lfs::core::param::BackgroundMode::SolidColor &&
                            training_ops_->masks->solid_color_transmittance_penalty &&
                            solid_bg_hole_sealing_enabled_.load(std::memory_order_acquire) &&
                            ((iter - 1) % kSolidPenaltyStride == 0) &&
                            step_params.mask_mode == lfs::core::param::MaskMode::None &&
                            step_params.bg_color == lfs::core::param::OptimizationParameters{}.bg_color &&
                            !rgba_solid_composite && !in_popspa && !in_sparsification &&
                            iter < static_cast<int>(step_params.stop_refine) &&
                            output.alpha.is_valid() && output.alpha.device() == lfs::core::Device::GPU &&
                            output.alpha.dtype() == lfs::core::DataType::Float32 &&
                            gt_tile.is_valid() && gt_tile.device() == lfs::core::Device::GPU &&
                            gt_tile.ndim() == 3 && gt_tile.shape()[0] == 3 &&
                            (gt_tile.dtype() == lfs::core::DataType::Float32 ||
                             gt_tile.dtype() == lfs::core::DataType::UInt8) &&
                            gt_tile.shape()[1] * gt_tile.shape()[2] == output.alpha.numel() &&
                            (!tile_grad_alpha.is_valid() ||
                             (tile_grad_alpha.device() == lfs::core::Device::GPU &&
                              tile_grad_alpha.dtype() == lfs::core::DataType::Float32 &&
                              tile_grad_alpha.numel() == output.alpha.numel()))) {
                            const size_t n_pixels = output.alpha.numel();
                            const size_t norm_pixels =
                                (source_gt.is_valid() && source_gt.ndim() == 3)
                                    ? source_gt.shape()[1] * source_gt.shape()[2]
                                    : n_pixels;
                            const float weight =
                                norm_pixels > 0
                                    ? 0.5f * static_cast<float>(kSolidPenaltyStride) *
                                          std::max(0.0f, 1.0f - step_params.lambda_dssim) /
                                          static_cast<float>(norm_pixels)
                                    : 0.0f;
                            const lfs::core::Tensor& raw_support = view_lens ? owned_support : float_roi();
                            const bool support_ok =
                                !raw_support.is_valid() ||
                                (raw_support.device() == lfs::core::Device::GPU &&
                                 raw_support.dtype() == lfs::core::DataType::Float32 &&
                                 raw_support.numel() == n_pixels);
                            if (support_ok && weight > 0.0f) {
                                const bool grad_alpha_was_valid = tile_grad_alpha.is_valid();
                                if (!grad_alpha_was_valid) {
                                    if (!solid_penalty_grad_alpha_.is_valid() ||
                                        solid_penalty_grad_alpha_.shape() != output.alpha.shape() ||
                                        solid_penalty_grad_alpha_.device() != lfs::core::Device::GPU ||
                                        solid_penalty_grad_alpha_.dtype() != lfs::core::DataType::Float32 ||
                                        !solid_penalty_grad_alpha_.is_contiguous()) {
                                        solid_penalty_grad_alpha_ = lfs::core::Tensor::empty(
                                            output.alpha.shape(), lfs::core::Device::GPU, lfs::core::DataType::Float32);
                                    }
                                    tile_grad_alpha = solid_penalty_grad_alpha_;
                                } else if (!tile_grad_alpha.is_contiguous()) {
                                    tile_grad_alpha = tile_grad_alpha.contiguous();
                                }
                                const lfs::core::Tensor gt_c =
                                    gt_tile.is_contiguous() ? gt_tile : gt_tile.contiguous();
                                const lfs::core::Tensor alpha_c =
                                    output.alpha.is_contiguous() ? output.alpha : output.alpha.contiguous();
                                const lfs::core::Tensor support_c =
                                    raw_support.is_valid() && !raw_support.is_contiguous() ? raw_support.contiguous()
                                                                                           : raw_support;
                                training_ops_->masks->solid_color_transmittance_penalty(
                                    gt_c, alpha_c, support_c, tile_grad_alpha, step_params.bg_color, weight,
                                    /*accumulate=*/grad_alpha_was_valid);
                            }
                        }

                        current_phase = StepPhase::Backward;
                        lfs::core::push_gpu_range("rasterize_backward");
                        PerfBenchCollector::phase_mark(PerfBenchCollector::PhaseBoundary::BwdBegin, iter);
                        {
                            LFS_VRAM_SCOPE("train.rasterize_backward");
                            LOG_VRAM_DIFF("train.rasterize_backward");
                            const auto scale_by_view = [&] {
                                raster_grad.mul_(view_weight);
                                for (auto* grad : {&tile_grad_alpha, &tile_grad_depth, &tile_grad_normal, &tile_error_map}) {
                                    if (grad->is_valid())
                                        grad->mul_(view_weight);
                                }
                            };
                            const lfs::core::Tensor backward_error_map =
                                use_pixel_error_densification ? tile_error_map : lfs::core::Tensor{};
                            if (gsplat_frame) {
                                if (batch.size > 1)
                                    scale_by_view();
                                tile_context_guard.release();
                                // Strategies take no optimizer step on the last iteration, except with motion. An
                                // SH-rest gradient, 192 bytes per splat at degree 3, would only sit there unread.
                                const bool gaussians_will_step =
                                    run_gut_gaussian_backward &&
                                    (temporal_sample || in_popspa || in_sparsification ||
                                     iter < static_cast<int>(step_params.iterations));
                                // One backward supplies the whole SH-rest gradient, so SH-rest can step straight from
                                // its color gradients. The optimizer's lock below covers that step: the backward
                                // itself runs unlocked, as it waits for the GPU when it replays tile batches.
                                if (gaussians_will_step && batch.size == 1 && !temporal_sample && !in_popspa &&
                                    !in_sparsification)
                                    gaussian_optimizer.arm_fused_shN_step(iter);
                                pending_shN_step = gsplat_train_backward(
                                    *training_ops_->gsplat, gsplat_saved_, *cam, gsplat_mode,
                                    {.image = raster_grad,
                                     .alpha = tile_grad_alpha,
                                     .depth = tile_grad_depth,
                                     .normal = tile_grad_normal},
                                    strategy_->get_model(), gaussian_optimizer,
                                    {.error_map = backward_error_map,
                                     .edge_weight_map = edge_weight_scoring_active_ ? edge_weight_map : lfs::core::Tensor{},
                                     .edge_scores = edge_weight_scoring_active_ ? edge_score_scratch : lfs::core::Tensor{},
                                     .flatten_weight = normal_supervision_started
                                                           ? step_params.normal_flatten_weight * view_weight
                                                           : 0.f,
                                     .temporal = temporal_sample ? &*temporal_sample : nullptr,
                                     .temporal_gradient_scratch =
                                         temporal_sample ? &batch.fastgs_temporal_gradients : nullptr,
                                     .value_only_geometry_grad = value_only_geom,
                                     .discard_sh_rest = !gaussians_will_step});
                                if (edge_weight_scoring_active_) {
                                    strategy_->on_edge_score_accumulated(iter);
                                }
                            } else {
                                tile_context_guard.release();
                                const auto resolve_fast_count = [&]() -> std::optional<lfs::Error> {
                                    const auto& fast_ops = *training_ops_->fast;
                                    auto count_result = fast_ops.resolve_deferred_count(fast_saved_, false);
                                    if (count_result.code == lfs::gpu_ops::RasterResult::Code::Pending)
                                        count_result = fast_ops.resolve_deferred_count(fast_saved_, true);
                                    if (count_result.code == lfs::gpu_ops::RasterResult::Code::CapacityOverflow) {
                                        retry_fast_capacity = true;
                                        LOG_DEBUG("Replaying iteration {} after FastGS capacity growth: {}",
                                                  iter, count_result.message);
                                    } else if (count_result.code != lfs::gpu_ops::RasterResult::Code::Success) {
                                        lfs::core::pop_gpu_range(); // rasterize_backward
                                        lfs::core::pop_gpu_range(); // rasterize
                                        return fast_raster_error(count_result);
                                    } else {
                                        resolved_fast_has_work = count_result.has_work;
                                    }
                                    return std::nullopt;
                                };
                                // A backend that hands its rows to the strategy needs the count for the backward. The
                                // loss keeps the GPU busy until then, so it is known by now or soon.
                                if (deferred_fast_count && training_ops_->fast->visible_rows) {
                                    deferred_fast_count = false;
                                    if (auto error = resolve_fast_count())
                                        return std::move(*error);
                                }
                                if (retry_fast_capacity || !resolved_fast_has_work) {
                                    cleanup_tile_context();
                                } else if (run_fastgs_gaussian_backward && !popspa_empty_view) {
                                    if (edge_weight_scoring_active_) {
                                        LFS_ASSERT_MSG(
                                            edge_weight_map.is_valid() && edge_weight_map.ndim() == 2 &&
                                                edge_weight_map.dtype() == lfs::core::DataType::Float32 &&
                                                edge_weight_map.shape()[0] == static_cast<size_t>(output.height) &&
                                                edge_weight_map.shape()[1] == static_cast<size_t>(output.width),
                                            "cached edge-weight map dimensions must match FastGS context");
                                    }
                                    // Refinement excludes readers through the topology lock. In-place
                                    // Adam writes need the same exclusion as the ordinary optimizer step.
                                    std::unique_lock model_write_lock(strategy_->is_refining(iter) ? render_mutex_ : model_access_mutex_);
                                    if (temporal_fastgs && batch.size > 1)
                                        scale_by_view();
                                    auto& model = strategy_->get_model();
                                    const auto& fast_ops = *training_ops_->fast;
                                    const bool scores_edges = fused_extra_gradients.edge_scores.is_valid();
                                    const bool folds_stats =
                                        fastgs_strategy_hooks_at_start && !in_popspa && !in_sparsification;
                                    bool edge_handled = false;
                                    FastGSFusedMrnfHooks mrnf_hooks;
                                    // The strategy must not fold a frame whose overflow is still to be found.
                                    if (fast_ops.visible_rows && !deferred_fast_count && (scores_edges || folds_stats)) {
                                        fused_extra_gradients.on_visible_rows =
                                            [&](const lfs::core::Tensor& rows, const bool fused_mrnf_applied) {
                                                if (scores_edges) {
                                                    strategy_->on_edge_score_accumulated_sparse(iter, rows);
                                                    edge_handled = true;
                                                }
                                                if (!folds_stats)
                                                    return;
                                                if (fused_mrnf_applied && mrnf_hooks.fold_prepared)
                                                    strategy_->commit_fastgs_fused_mrnf_hooks(mrnf_hooks);
                                                else
                                                    static_cast<void>(strategy_->fold_step_stats_sparse(iter, rows));
                                            };
                                        if (folds_stats && fast_ops.fused_mrnf) {
                                            // The next step's post_backward noise is fused only when nothing
                                            // reads the model between this backward and that post_backward.
                                            const int total_iterations = get_total_iterations();
                                            const bool allow_noise =
                                                !pose_refinement_ && iter < total_iterations &&
                                                !(evaluator_->is_enabled() && evaluator_->should_evaluate(iter, total_iterations)) &&
                                                std::find(step_params.save_steps.begin(), step_params.save_steps.end(),
                                                          static_cast<size_t>(iter)) == step_params.save_steps.end() &&
                                                (params_.dataset.timelapse_images.empty() ||
                                                 iter % params_.dataset.timelapse_every != 0) &&
                                                !(get_active_sparsify_steps() > 0 && iter == get_sparsity_boundary_iteration());
                                            if (strategy_->prepare_fastgs_fused_mrnf_hooks(iter, allow_noise, mrnf_hooks)) {
                                                fused_extra_gradients.fold = mrnf_hooks.fold;
                                                fused_extra_gradients.noise = mrnf_hooks.noise;
                                            }
                                        }
                                    }
                                    if (fused_extra_gradients.sky.weight > 0.0f &&
                                        (!lidar_priors_active_ || !lidar_surface_clamp_active(iter)) &&
                                        output.alpha.is_valid() && output.alpha.ndim() == 3 &&
                                        output.alpha.shape()[0] == 1 && output.alpha.is_contiguous()) {
                                        fused_extra_gradients.sky.alpha = output.alpha.squeeze(0);
                                    }
                                    if (!in_popspa && !temporal_fastgs && !in_sparsification) {
                                        const bool planarity_gated =
                                            lidar_priors_active_ && lidar_priors_ &&
                                            lidar_priors_->has_support_shell();
                                        fused_extra_gradients.clamp = prepare_fused_elongation_clamp(
                                            model, gaussian_optimizer, step_params.max_elongation_ratio,
                                            nonplanar_min_thickness_ratio(
                                                step_params.max_elongation_ratio,
                                                step_params.max_flatness_ratio,
                                                planarity_gated),
                                            planarity_gated ? &lidar_priors_->masks().planar_surfel : nullptr,
                                            planarity_gated);
                                    }
                                    waitForModelReaders();
                                    const bool fused_step = fast_train_backward(
                                        fast_ops, fast_saved_, fast_frame, *cam,
                                        {.image = raster_grad,
                                         .alpha = tile_grad_alpha,
                                         .depth = tile_grad_depth,
                                         .normal = tile_grad_normal},
                                        model, gaussian_optimizer, backward_error_map, densification_type, iter,
                                        fused_extra_gradients, color_variance, in_popspa,
                                        temporal_fastgs ? &batch.fastgs_temporal_gradients : nullptr);
                                    if (deferred_fast_count) {
                                        if (auto error = resolve_fast_count())
                                            return std::move(*error);
                                    }
                                    const bool stepped = !retry_fast_capacity && resolved_fast_has_work;
                                    if (stepped && fused_step)
                                        gaussian_optimizer.commit_fastgs_fused_adam(iter);
                                    if (stepped && fused_extra_gradients.clamp.enabled)
                                        fastgs_elongation_fused_this_step = true;
                                    fused_extra_gradients.clamp = {};
                                    fused_extra_gradients.sky.alpha = {};
                                    fused_extra_gradients.on_visible_rows = {};
                                    fused_extra_gradients.fold = {};
                                    fused_extra_gradients.noise = {};
                                    if (stepped && scores_edges && !edge_handled) {
                                        strategy_->on_edge_score_accumulated(iter);
                                    }
                                    if (stepped)
                                        recordParamsReady();
                                } else {
                                    cleanup_tile_context();
                                }
                            }
                        }
                        lfs::core::pop_gpu_range();
                    }

                    lfs::core::pop_gpu_range(); // End rasterize
                }

                if (retry_fast_capacity) {
                    // The appearance updates come after this return, so the replay only has to start from clean
                    // gradients. The bilateral grid's backward overwrites its gradient; PPISP's accumulates.
                    if (ppisp_)
                        ppisp_->zero_grad();
                    pipelined_mask_ = std::move(delivered_priors.mask);
                    pipelined_depth_ = std::move(delivered_priors.depth);
                    pipelined_normal_ = std::move(delivered_priors.normal);
                    return StepDisposition::Retry;
                }
                if (!resolved_fast_has_work) {
                    // With a deferred count, the loss and the backwards ran before the count showed nothing visible.
                    // This return skips PPISP's optimizer step and its zero_grad, so its gradients are dropped here.
                    if (ppisp_)
                        ppisp_->zero_grad();
                    if (auto degenerate = check_invisible_iteration(iter))
                        return std::move(*degenerate);
                    LOG_DEBUG("Skipping iteration {} - no visible primitives", iter);
                    return iter < get_total_iterations() && !stop_requested_.load() && !stop_token.stop_requested()
                               ? StepDisposition::Continue
                               : StepDisposition::Stop;
                }
                if (pose_refinement_ && fused_extra_gradients.grad_w2c.is_valid())
                    pose_refinement_->step(*cam, iter);
                if (update_gaussians_this_iter && strategy_ && !in_sparsification) {
                    strategy_->post_render(iter, r_output);
                }

                if (learning_fit && tiles_processed > 0)
                    learning_fit->update();
                if (calibration_correction_ && step_params.calibration_correction &&
                    CalibrationCorrection::report_due(iter, get_total_iterations(),
                                                      schedule.calibration_correction_start))
                    calibration_correction_->report(iter);
                if (tiles_processed == 0 && !in_popspa && !temporal_sample) {
                    if (auto degenerate = check_invisible_iteration(iter))
                        return std::move(*degenerate);
                    LOG_DEBUG("Skipping iteration {} - no visible primitives", iter);
                    return iter < get_total_iterations() && !stop_requested_.load() && !stop_token.stop_requested()
                               ? StepDisposition::Continue
                               : StepDisposition::Stop;
                }
                invisible_iteration_streak_ = 0;

                if (tiles_processed > 0)
                    update_camera_loss_heatmap(*cam, iter, loss_tensor_gpu, image_loss_gpu, mask_penalty_gpu);

                if (temporal_fastgs) {
                    // FastGS has already weighted these losses and their gradients per view.
                    for (const auto* loss : {&color_variance.loss, &fused_scale_reg_loss_gpu,
                                             &fused_erank_reg_loss_gpu,
                                             &fused_dc_reg_loss_gpu, &fused_sh_rest_reg_loss_gpu}) {
                        if (loss->is_valid())
                            loss_tensor_gpu = loss_tensor_gpu + loss->div(view_weight);
                    }
                }
                if (batch.size > 1) {
                    auto view_loss = loss_tensor_gpu.mul(view_weight);
                    batch.loss = batch.loss.is_valid() ? batch.loss + view_loss : std::move(view_loss);
                    if (batch.completed + 1 < batch.size)
                        return StepDisposition::AccumulatedView;
                    loss_tensor_gpu.copy_from(batch.loss);
                }

                if (temporal_sample) {
                    // All views and tiles have accumulated posed gradients into
                    // batch.fastgs_temporal_gradients. Run the FP64 temporal chain
                    // rule once per synchronized timestamp before releasing scratch.
                    if (batch.fastgs_temporal_gradients.means.is_valid()) {
                        auto& model = strategy_->get_model();
                        auto& means_grad = gaussian_optimizer.get_grad(ParamType::Means);
                        auto& rotation_grad = gaussian_optimizer.get_grad(ParamType::Rotation);
                        auto& opacity_grad = gaussian_optimizer.get_grad(ParamType::Opacity);
                        accumulate_temporal_gradients(
                            {model.means_raw(), model.rotation_raw(), model.opacity_raw()},
                            *temporal_sample, batch.fastgs_temporal_gradients,
                            means_grad, rotation_grad, opacity_grad);
                    }
                    // Release the batch scratch before refinement needs memory.
                    batch.temporal_pose = {};
                    batch.fastgs_temporal_gradients = {};
                }

                if (in_controller_phase) {
                    current_phase = StepPhase::OptimizerCommit;
                    // Controller phase: only update controller weights
                    lfs::core::push_gpu_range("controller_optimizer_step");
                    PerfBenchCollector::phase_mark(PerfBenchCollector::PhaseBoundary::OptBegin, iter);
                    LFS_VRAM_SCOPE("train.optimizer.ppisp_controller_step");
                    LOG_VRAM_DIFF("train.optimizer.ppisp_controller_step");
                    ppisp_controller_pool_->optimizer_step(ppisp_cam_idx);
                    ppisp_controller_pool_->zero_grad();
                    ppisp_controller_pool_->scheduler_step(ppisp_cam_idx);
                    ++mutation_epoch_;
                    persistent_commit = true;
                    lfs::core::pop_gpu_range();
                } else {
                    // Default path has no controller_optimizer_step NVTX; mark the
                    // same OptBegin boundary at the start of the optimizer region.
                    PerfBenchCollector::phase_mark(PerfBenchCollector::PhaseBoundary::OptBegin, iter);
                    // Normal phase: regularization losses + optimizer steps for all components

                    if (!temporal_fastgs && color_variance.loss.is_valid())
                        loss_tensor_gpu = loss_tensor_gpu + color_variance.loss;

                    if (!temporal_fastgs && step_params.scale_reg_at(iter) > 0.0f) {
                        lfs::core::push_gpu_range("compute_scale_reg_loss");
                        LFS_VRAM_SCOPE("train.regularizers.scale_loss");
                        LOG_VRAM_DIFF("train.regularizers.scale_loss");
                        if (fastgs_path) {
                            if (fused_scale_reg_loss_gpu.is_valid())
                                loss_tensor_gpu = loss_tensor_gpu + fused_scale_reg_loss_gpu;
                        } else {
                            auto scale_loss_result = compute_scale_reg_loss(strategy_->get_model(), gaussian_optimizer, step_params);
                            if (!scale_loss_result) {
                                return lfs::from_legacy_expected<StepDisposition>(
                                           std::unexpected(scale_loss_result.error()),
                                           lfs::LegacyErrorContext{
                                               .code = lfs::ErrorCode::Internal,
                                               .domain = lfs::ErrorDomain::Training,
                                               .operation = "scale regularization loss",
                                               .source = LFS_SOURCE_SITE_CURRENT(),
                                           })
                                    .error();
                            }
                            loss_tensor_gpu = loss_tensor_gpu + *scale_loss_result;
                        }
                        lfs::core::pop_gpu_range();
                    }
                    if (!temporal_fastgs && fused_erank_reg_loss_gpu.is_valid())
                        loss_tensor_gpu = loss_tensor_gpu + fused_erank_reg_loss_gpu;
                    if (!temporal_fastgs && fused_dc_reg_loss_gpu.is_valid())
                        loss_tensor_gpu = loss_tensor_gpu + fused_dc_reg_loss_gpu;
                    if (!temporal_fastgs && fused_sh_rest_reg_loss_gpu.is_valid())
                        loss_tensor_gpu = loss_tensor_gpu + fused_sh_rest_reg_loss_gpu;

                    if (step_params.opacity_reg > 0.0f) {
                        lfs::core::push_gpu_range("compute_opacity_reg_loss");
                        LFS_VRAM_SCOPE("train.regularizers.opacity_loss");
                        LOG_VRAM_DIFF("train.regularizers.opacity_loss");
                        if (fastgs_path && !temporal_fastgs) {
                            if (fused_opacity_reg_loss_gpu.is_valid())
                                loss_tensor_gpu = loss_tensor_gpu + fused_opacity_reg_loss_gpu;
                        } else {
                            auto opacity_loss_result = compute_opacity_reg_loss(
                                strategy_->get_model(), gaussian_optimizer, step_params);
                            if (!opacity_loss_result) {
                                return lfs::from_legacy_expected<StepDisposition>(
                                           std::unexpected(opacity_loss_result.error()),
                                           lfs::LegacyErrorContext{
                                               .code = lfs::ErrorCode::Internal,
                                               .domain = lfs::ErrorDomain::Training,
                                               .operation = "opacity regularization loss",
                                               .source = LFS_SOURCE_SITE_CURRENT(),
                                           })
                                    .error();
                            }
                            loss_tensor_gpu = loss_tensor_gpu + *opacity_loss_result;
                        }
                        lfs::core::pop_gpu_range();
                    }

                    if (pose_refinement_ && pose_refinement_->reports_at(iter)) {
                        std::unique_lock render_lock(render_mutex_);
                        pose_refinement_->commit();
                        LOG_INFO("{}", pose_refinement_->summary(iter));
                    }

                    if (!in_popspa && bilateral_grid_ && step_params.bilateral_grid_active()) {
                        const bool grid_active_this_iter =
                            !step_params.use_exposure_correction ||
                            iter >= step_params.exposure_correction_grid_start_iter;
                        if (grid_active_this_iter) {
                            current_phase = StepPhase::OptimizerCommit;
                            LFS_VRAM_SCOPE("train.bilateral_grid.step");
                            LOG_VRAM_DIFF("train.bilateral_grid.step");
                            const float tv_weight = step_params.tv_loss_weight;

                            const int normalization = view_lens ? grid_tv_samples_ : 0;
                            const bool periodic = view_lens && view_lens->model_type == core::CameraModelType::EQUIRECTANGULAR;
                            if (is_loss_readback_iteration(iter)) {
                                loss_tensor_gpu = loss_tensor_gpu + bilateral_grid_->tv_loss_gpu(cam->photograph_uid(), normalization, periodic) * tv_weight;
                            }
                            bilateral_grid_->step_image(cam->photograph_uid(), tv_weight, normalization, periodic);
                            ++mutation_epoch_;
                            persistent_commit = true;
                        }
                    }

                    if (ppisp_ && step_params.ppisp_active() && !ppisp_frozen) {
                        current_phase = StepPhase::OptimizerCommit;
                        lfs::core::push_gpu_range("ppisp_reg_and_step");
                        LFS_VRAM_SCOPE("train.ppisp.reg_and_step");
                        LOG_VRAM_DIFF("train.ppisp.reg_and_step");

                        if (auto ppisp_reg = ppisp_->reg_forward_and_backward(is_loss_readback_iteration(iter));
                            ppisp_reg.is_valid()) {
                            loss_tensor_gpu = loss_tensor_gpu + ppisp_reg;
                        }
                        ppisp_->optimizer_step(/*zero_grad_after=*/true);
                        if (step_params.use_exposure_correction) {
                            lfs::core::push_gpu_range("ppisp_project_mean");
                            ppisp_->project_mean();
                            lfs::core::pop_gpu_range();
                        }
                        ppisp_->scheduler_step();
                        ++mutation_epoch_;
                        persistent_commit = true;

                        lfs::core::pop_gpu_range();
                    }
                }

                if (in_popspa) {
                    auto& model = strategy_->get_model();
                    auto regularization = popspa_controller_.regularization(
                        model.opacity_raw(), model.scaling_raw(),
                        gaussian_optimizer.get_grad(ParamType::Opacity),
                        gaussian_optimizer.get_grad(ParamType::Scaling));
                    if (!regularization)
                        return std::move(regularization).error();
                    sparsity_loss_gpu = std::move(*regularization);
                    if (ppisp_)
                        ppisp_->zero_grad();
                    if (bilateral_grid_)
                        bilateral_grid_->zero_grad();
                }

                // Defer the terminal iteration's progress render until post-loop loss readbacks drain,
                // so non-TTY logs do not record the final line with a stale loss.
                if (progress_ && iter < get_total_iterations()) {
                    progress_->update(
                        iter,
                        current_loss_.load(),
                        static_cast<int>(reported_gaussian_count(strategy_->get_model())),
                        get_progress_phase(iter, in_controller_phase));
                }

                // Loss readback at intervals, async: enqueue the D2H into the
                // pinned ring and report harvested samples from earlier iterations
                // — no pipeline stall.
                if (is_loss_readback_iteration(iter)) {
                    lfs::core::Tensor total_loss = sparsity_loss_gpu.numel() > 0
                                                       ? (loss_tensor_gpu + sparsity_loss_gpu)
                                                       : loss_tensor_gpu;
                    // With a crop box, the image terms measure only the box, whatever weight the pixels
                    // outside it train with; the regularizers stay as they are.
                    lfs::core::Tensor region_weight;
                    if (reported_image_loss.is_valid()) {
                        total_loss = total_loss - reported_image_loss + region_image_loss;
                        region_weight = roi_report_region_sum_;
                    }
                    if (auto harvested = harvestLossReadbacks(false, in_controller_phase); !harvested) {
                        return lfs::from_legacy_expected<StepDisposition>(
                                   std::unexpected(harvested.error()),
                                   lfs::LegacyErrorContext{
                                       .code = lfs::ErrorCode::Internal,
                                       .domain = lfs::ErrorDomain::Training,
                                       .operation = "harvest loss readbacks",
                                       .source = LFS_SOURCE_SITE_CURRENT(),
                                   })
                            .error();
                    }
                    submitLossReadback(total_loss, iter, region_weight);
                }

                if (update_gaussians_this_iter && !in_sparsification && !fastgs_strategy_hooks_at_start) {
                    strategy_->pre_step(iter, r_output);
                }

                const bool save_regular_phase_output =
                    get_active_sparsify_steps() > 0 &&
                    iter == get_sparsity_boundary_iteration();
                TrainerProjectSavePolicy project_save_policy;
                std::optional<std::filesystem::path> step_project_path;
                {
                    std::lock_guard lock(project_snapshot_mutex_);
                    project_save_policy = trainer_project_save_policy_;
                    if (live_project_path_ &&
                        !live_project_path_->empty()) {
                        step_project_path = *live_project_path_;
                    }
                }
                const bool may_save_at_step_boundary =
                    project_save_policy.at_step_boundaries &&
                    step_project_path.has_value();

                {
                    DeferredEvents deferred;
                    {
                        // Same rationale as the post_backward lock above: only block the
                        // render thread when topology actually changes this iteration. The
                        // optimizer step's in-place writes are ordered against the viewer by
                        // the interop semaphore (the render waits for the step's signal before
                        // reading), so the CPU write-lock is needed only for reallocation.
                        std::unique_lock<std::shared_mutex> lock(render_mutex_, std::defer_lock);
                        std::unique_lock<std::shared_mutex> model_write_lock(model_access_mutex_, std::defer_lock);
                        const bool refining = update_gaussians_this_iter && strategy_->is_refining(iter);
                        const bool morton_here =
                            morton_due && !fastgs_strategy_hooks_at_start && !in_sparsification;
                        const bool sky_prune_here =
                            update_gaussians_this_iter && !in_sparsification && !fastgs_strategy_hooks_at_start &&
                            sky_floater_prune_due(iter, refining, step_params);
                        const bool need_exclusive = refining || morton_here || sky_prune_here;
                        if (need_exclusive) {
                            lock.lock();
                        } else {
                            // Non-refining in-place writes: hold the model-access lock
                            // exclusive across the optimizer step so viewer/metric
                            // readers (which take it shared) cannot enter mid-write and
                            // tear the model. Refining excludes them via render_mutex_.
                            model_write_lock.lock();
                        }
                        // One-lock complete: see fastgs post_backward block above.
                        std::unique_lock<std::mutex> combined_model_lock;
                        if (need_exclusive && scene_) {
                            combined_model_lock = scene_->acquireCombinedModelExclusive();
                        }
                        // Drain in-flight reader events immediately before the optimizer
                        // step's in-place writes — not only at the loop top — so the
                        // trainer stream is ordered after any read that began mid-step.
                        // The exclusive lock (when refining) additionally bars new readers.
                        waitForModelReaders();
                        // First under the lock, while the model is still the one the backward saw: the noise,
                        // refinement, reordering and SH degree changes below would not match its color gradients.
                        if (pending_shN_step) {
                            LFS_VRAM_SCOPE("train.optimizer.shN_step");
                            install_cropbox_view_damping(strategy_->get_model(), gaussian_optimizer, *cam);
                            // Set before the step: running out of memory from here on must never repeat the iteration,
                            // which would step SH-rest twice.
                            ++mutation_epoch_;
                            persistent_commit = true;
                            gaussian_optimizer.step_shN_from_color_grad(*pending_shN_step);
                            pending_shN_step.reset();
                        }
                        // Densify-window Vulkan drop/re-import for single-buffer q16
                        // commit (only when this path owns post_backward densify).
                        struct DensifyBarrierGuard {
                            Trainer* self = nullptr;
                            bool held = false;
                            explicit DensifyBarrierGuard(Trainer* t, bool need) : self(t) {
                                if (need && self) {
                                    const auto result = self->beginExportableDensifyBarrier();
                                    if (result == ExportableDensifyBarrierBegin::Failed) {
                                        throw std::runtime_error(
                                            "Failed to begin exportable densify barrier");
                                    }
                                    held = result == ExportableDensifyBarrierBegin::Acquired;
                                }
                            }
                            ~DensifyBarrierGuard() {
                                if (held && self) {
                                    (void)self->endExportableDensifyBarrier();
                                }
                            }
                            DensifyBarrierGuard(const DensifyBarrierGuard&) = delete;
                            DensifyBarrierGuard& operator=(const DensifyBarrierGuard&) = delete;
                        } densify_barrier(
                            this,
                            (refining || morton_here) && !in_sparsification &&
                                !fastgs_strategy_hooks_at_start);
                        LFS_VRAM_SCOPE("train.optimizer.strategy_step");
                        LOG_VRAM_DIFF("train.optimizer.strategy_step");
                        auto& model = strategy_->get_model();
                        const size_t model_size_before = static_cast<size_t>(model.size());

                        // Python hook: pre-optimizer-step (post-backward, pre-step)
                        {
                            lfs::training::HookContext ctx{
                                .iteration = iter,
                                .loss = current_loss_.load(),
                                .num_gaussians = strategy_ ? reported_gaussian_count(strategy_->get_model()) : 0,
                                .is_refining = strategy_ ? strategy_->is_refining(iter) : false,
                                .trainer = this};
                            lfs::training::CommandCenter::instance().set_phase(lfs::training::TrainingPhase::OptimizerStep);
                            lfs::training::CommandCenter::instance().update_snapshot(
                                ctx, get_total_iterations(), is_paused_.load(), is_running_.load(), stop_requested_.load(),
                                lfs::training::TrainingPhase::OptimizerStep);
                            lfs::training::ControlBoundary::instance().notify(lfs::training::ControlHook::PreOptimizerStep, ctx);
                        }

                        if (update_gaussians_this_iter && !in_sparsification && !fastgs_strategy_hooks_at_start) {
                            current_phase = StepPhase::RefinementCommit;
                            ++mutation_epoch_;
                            persistent_commit = true;
                            if (lidar_priors_active_ && lidar_priors_ && refining && iter >= 200 &&
                                !step_params.geometry_frozen()) {
                                (void)enforce_lidar_support_shell(step_params, iter, /*readback_count=*/false);
                            }
                            // GUT and temporal FastGS steps refine here, under the locks above.
                            spend_sky_votes(iter, refining, step_params);
                            post_backward_or_undo(iter, r_output, refine_undone);
                            const float post_refine_flatness =
                                effective_lidar_flatness_ratio(iter, step_params.max_flatness_ratio);
                            const bool planarity_gated_flatness =
                                lidar_priors_active_ && lidar_priors_ && lidar_priors_->has_support_shell();
                            enforce_model_flatness(
                                model,
                                post_refine_flatness,
                                planarity_gated_flatness ? &lidar_priors_->masks().flat_class : nullptr,
                                planarity_gated_flatness);
                            if (lidar_priors_active_ && lidar_priors_ && refining && iter >= 200 &&
                                !step_params.geometry_frozen()) {
                                (void)enforce_lidar_support_shell(step_params, iter, /*readback_count=*/false);
                            }
                            const float post_refine_min_thickness = nonplanar_min_thickness_ratio(
                                step_params.max_elongation_ratio,
                                step_params.max_flatness_ratio,
                                planarity_gated_flatness);
                            // As at the start of a FastGS step. Outside these cases a 3DGUT step has not written
                            // scales yet, and its noise moves positions only.
                            const bool skip_repeated_elongation =
                                run_gut_gaussian_backward && !temporal_sample && !in_popspa &&
                                elongation_still_clamped(post_refine_min_thickness) &&
                                !need_exclusive && !lidar_priors_active_ && !model.has_frozen_ranges() &&
                                strategy_->get_optimizer().cropbox_lr_scale() != 0.0f &&
                                !(post_refine_flatness > 0.0f && post_refine_flatness < 1.0f) &&
                                static_cast<size_t>(model.size()) == model_size_before;
                            if (!skip_repeated_elongation) {
                                enforce_model_elongation(
                                    model, &strategy_->get_optimizer(),
                                    step_params.max_elongation_ratio,
                                    post_refine_min_thickness,
                                    planarity_gated_flatness ? &lidar_priors_->masks().planar_surfel : nullptr,
                                    planarity_gated_flatness);
                            }
                            maybe_morton_reorder(iter);
                        }
                        if (!fastgs_path && !in_popspa) {
                            // Refine may have changed the rows since the forward pass.
                            install_cropbox_view_damping(model, strategy_->get_optimizer(), *cam);
                        }

                        if (update_gaussians_this_iter) {
                            current_phase = strategy_->is_refining(iter)
                                                ? StepPhase::RefinementCommit
                                                : StepPhase::OptimizerCommit;
                            ++mutation_epoch_;
                            persistent_commit = true;
                            const float commit_flatness =
                                effective_lidar_flatness_ratio(iter, step_params.max_flatness_ratio);
                            const bool planarity_gated_flatness =
                                lidar_priors_active_ && lidar_priors_ && lidar_priors_->has_support_shell();
                            const lfs::core::Tensor* step_flat_mask =
                                planarity_gated_flatness ? &lidar_priors_->masks().flat_class : nullptr;
                            const lfs::core::Tensor* step_planar_mask =
                                planarity_gated_flatness ? &lidar_priors_->masks().planar_surfel : nullptr;
                            if (in_popspa) {
                                if (auto projected = popspa_controller_.after_backward(model.opacity_raw()); !projected)
                                    return std::move(projected).error();
                                gaussian_optimizer.step(iter, false);
                                gaussian_optimizer.zero_grad(iter);
                                enforce_model_flatness(
                                    model, commit_flatness,
                                    step_flat_mask, planarity_gated_flatness);
                                enforce_model_elongation(
                                    model, &gaussian_optimizer,
                                    step_params.max_elongation_ratio,
                                    nonplanar_min_thickness_ratio(
                                        step_params.max_elongation_ratio,
                                        step_params.max_flatness_ratio,
                                        planarity_gated_flatness),
                                    step_planar_mask,
                                    planarity_gated_flatness);
                                if (auto advanced = popspa_controller_.finish_optimization_step(); !advanced)
                                    return std::move(advanced).error();
                                popspa_completed_iteration_.store(iter, std::memory_order_release);
                            } else {
                                strategy_->step(iter);
                                bool post_bwd_mutated_scales = false;
                                if (commit_flatness > 0.0f &&
                                    (!lidar_priors_active_ || (iter % 10 == 0))) {
                                    enforce_model_flatness(
                                        model, commit_flatness,
                                        step_flat_mask, planarity_gated_flatness);
                                    if (commit_flatness < 1.0f) {
                                        post_bwd_mutated_scales = true;
                                    }
                                }
                                if (lidar_priors_active_ && lidar_priors_ &&
                                    step_params.lidar_solid_field && lidar_priors_->has_solid_field() &&
                                    (iter == 3000 || iter == 5500)) {
                                    static_cast<void>(lidar_priors_->ops().finalize_transients(lidar_priors_->state()));
                                }
                                if (lidar_priors_active_ && lidar_priors_ && iter >= 200 &&
                                    ((lidar_surface_clamp_active(iter) && iter % 50 == 0) ||
                                     iter == get_total_iterations())) {
                                    (void)enforce_lidar_support_shell(step_params, iter, /*readback_count=*/false);
                                    post_bwd_mutated_scales = true;
                                }
                                const float commit_min_thickness = nonplanar_min_thickness_ratio(
                                    step_params.max_elongation_ratio,
                                    step_params.max_flatness_ratio,
                                    planarity_gated_flatness);
                                if (!fastgs_elongation_fused_this_step || post_bwd_mutated_scales) {
                                    enforce_model_elongation(
                                        model, &strategy_->get_optimizer(),
                                        step_params.max_elongation_ratio,
                                        commit_min_thickness,
                                        step_planar_mask,
                                        planarity_gated_flatness);
                                }
                                last_elongation_clamp_ = elongation_clamp(commit_min_thickness);
                                if (skybox_grad_accumulated && skybox_) {
                                    lfs::core::push_gpu_range("skybox_step");
                                    skybox_->step();
                                    lfs::core::pop_gpu_range();
                                }

                                batch.committed = temporal_sample.has_value();
                            }
                        }

                        if (save_regular_phase_output &&
                            may_save_at_step_boundary) {
                            LOG_INFO(
                                "Capturing regular-phase .licht generation at iteration {} before sparsity pruning",
                                iter);
                            // This boundary capture has priority over a writer
                            // still in flight: otherwise the request would be
                            // coalesced until after pruning.
                            finish_project_writer();
                            if (need_exclusive) {
                                if (combined_model_lock.owns_lock()) {
                                    combined_model_lock.unlock();
                                }
                                lock.unlock();
                            } else {
                                model_write_lock.unlock();
                            }
                            const auto boundary = enqueue_project_save(*step_project_path, {}, {}, iter);
                            consume_requested_project_snapshot(iter, boundary);
                            // Service a layout retry before pruning, without consuming a newer save.
                            consume_requested_project_snapshot(iter, boundary);
                            if (need_exclusive) {
                                lock.lock();
                                if (scene_) {
                                    combined_model_lock =
                                        scene_->acquireCombinedModelExclusive();
                                }
                            } else {
                                model_write_lock.lock();
                            }
                            waitForModelReaders();
                        } else if (save_regular_phase_output) {
                            LOG_DEBUG(
                                "Skipping regular-phase project capture at iteration {}: trainer-initiated saves are not authorized",
                                iter);
                        }

                        const bool topology_changed =
                            static_cast<size_t>(model.size()) != model_size_before;
                        if (topology_changed) {
                            syncTrainingSceneTopology(scene_, model, /*notify_viewport=*/false);
                            if (params_.optimization.max_cap > 0 &&
                                model_size_before < static_cast<size_t>(params_.optimization.max_cap) &&
                                static_cast<size_t>(model.size()) >= static_cast<size_t>(params_.optimization.max_cap))
                                lfs::diagnostics::VramProfiler::instance().mark("splat_cap_reached");
                        }
                        if (auto result = ensureModelTensorAllocatorStorage(model, "strategy step"); !result) {
                            return lfs::from_legacy_expected<StepDisposition>(
                                       std::unexpected(result.error()),
                                       lfs::LegacyErrorContext{
                                           .code = lfs::ErrorCode::Internal,
                                           .domain = lfs::ErrorDomain::Training,
                                           .operation = "ensure model tensor allocator storage (strategy step)",
                                           .source = LFS_SOURCE_SITE_CURRENT(),
                                       })
                                .error();
                        }

                        if (topology_changed || refining) {
                            // Reclaim genuine pool tails after densify/prune/refine spikes
                            // without stalling every step on a device-wide sync.
                            lfs::core::Tensor::trim_memory_pool_if_reserved_unused_exceeds(
                                topology_trim_threshold(
                                    lfs::core::gpu_backend_memory_info(lfs::core::default_gpu_backend(), false).free_bytes));
                        }

                        // End-of-step: parameters are consistent until the next
                        // step's writes; readers wait on this point.
                        current_phase = StepPhase::Publish;
                        recordParamsReady();
                        if (refining && !fastgs_strategy_hooks_at_start) {
                            training_session_ops().resize_arena("B1 refine", false);
                        }
                    }

                    if (skybox_grad_accumulated && skybox_ &&
                        (iter == 1 || (iter <= 500 && iter % 100 == 0) || iter % 500 == 0)) {
                        publish_skybox_snapshot();
                    }

                    // Clean evaluation - let the evaluator handle everything
                    // POPSpa may still compact at this iteration's boundary,
                    // including a zero-step recovery. Evaluate after Complete.
                    const bool defer_popspa_final_eval = popspa_enabled() && iter == get_total_iterations();
                    if (!defer_popspa_final_eval && evaluator_->is_enabled() && evaluator_->should_evaluate(iter, get_total_iterations())) {
                        lfs::diagnostics::VramProfiler::instance().mark("evaluation");
                        prepare_evaluation_workspaces();
                        evaluator_->print_evaluation_header(iter);
                        eval_ppisp_applied_.store(0);
                        eval_ppisp_exif_.store(0);
                        eval_ppisp_nearest_.store(0);
                        const auto evaluation_image_loader = getActiveImageLoader();
                        evaluation_active_.store(true, std::memory_order_release);
                        auto evaluation_guard = makeScopeGuard([this] {
                            evaluation_active_.store(false, std::memory_order_release);
                        });
                        auto metrics = evaluate_model(iter,
                                                      evaluation_image_loader.get(),
                                                      [this, iter, stop_token] {
                                                          return service_evaluation_controls(iter, stop_token);
                                                      });
                        service_evaluation_controls(iter, stop_token);
                        if (metrics.cancelled) {
                            LOG_INFO("Final evaluation stopped at iteration {}", iter);
                        } else if (!metrics.valid) {
                            auto error = lfs::make_error(lfs::ErrorInit{
                                .code = lfs::ErrorCode::FailedPrecondition,
                                .domain = lfs::ErrorDomain::Training,
                                .user_message = "Evaluation produced no valid metrics.",
                                .detail = std::format(
                                    "Evaluation at iteration {} skipped every view or produced no valid metric values",
                                    iter),
                                .detection = LFS_SOURCE_SITE_CURRENT(),
                            });
                            LOG_ERROR("{}", lfs::format_for_developer(error));
                            if (!deferred_evaluation_error_)
                                deferred_evaluation_error_ = std::move(error);
                        }
                        if (PerfBenchCollector::enabled() && metrics.valid) {
                            PerfBenchCollector::instance().set_psnr(metrics.psnr);
                        }
                        log_eval_appearance();
                        LOG_INFO("{}", metrics.to_string());
                        for (const auto& line : metrics.mask_set_summaries())
                            LOG_INFO("{}", line);
                        if (ppisp_ && step_params.ppisp_active() && ppisp_->isFinalized()) {
                            ppisp_->log_eval_diagnostics();
                        }
                        if (bilateral_grid_ && step_params.bilateral_grid_active()) {
                            bilateral_grid_->log_eval_diagnostics();
                        }
                        if (!metrics.cancelled)
                            latest_evaluation_ = std::move(metrics);
                        // B2: retain only the current active shape after evaluation.
                        if (training_ops_ != nullptr && training_ops_->photometric != nullptr)
                            training_ops_->photometric->shrink_to_required(photo_saved_);
                    }

                    current_phase = StepPhase::TerminalCleanup;

                    // Publish a project generation at specified steps unless
                    // the sparsity-boundary save already handled it.
                    for (size_t save_step : step_params.save_steps) {
                        if (iter == static_cast<int>(save_step) &&
                            iter != get_total_iterations() &&
                            !save_regular_phase_output) {
                            if (may_save_at_step_boundary) {
                                // Preserve every configured checkpoint at its
                                // requested iteration. Drain an earlier writer
                                // and any request it deferred before queueing
                                // this step's snapshot.
                                wait_for_project_writer();
                                consume_requested_project_snapshot(iter);
                                wait_for_project_writer();
                                enqueue_project_save(*step_project_path, {}, {}, iter);
                            } else {
                                LOG_DEBUG(
                                    "Skipping step-boundary project save at iteration {}: trainer-initiated saves are not authorized",
                                    iter);
                            }
                        }
                    }

                    if (!params_.dataset.timelapse_images.empty() && iter % params_.dataset.timelapse_every == 0) {
                        for (const auto& img_name : params_.dataset.timelapse_images) {
                            auto train_cam = train_dataset_->get_camera_by_filename(img_name);
                            auto val_cam = val_dataset_ ? val_dataset_->get_camera_by_filename(img_name) : std::nullopt;
                            if (train_cam.has_value() || val_cam.has_value()) {
                                lfs::core::Camera* cam_to_use = train_cam.has_value() ? train_cam.value() : val_cam.value();

                                // Image size isn't correct until the image has been loaded once
                                // If we use the camera before it's loaded, it will render images at the non-scaled size
                                if ((cam_to_use->camera_height() == cam_to_use->image_height() && params_.dataset.resize_factor != 1) ||
                                    (params_.dataset.max_width > 0 &&
                                     (cam_to_use->image_height() > params_.dataset.max_width ||
                                      cam_to_use->image_width() > params_.dataset.max_width))) {
                                    cam_to_use->load_image_size(params_.dataset.resize_factor, params_.dataset.max_width);
                                }

                                std::optional<RowOverride> hidden_noise;
                                if (const size_t noise_rows = noise_infill_rows(strategy_->get_model()); noise_rows > 0)
                                    hidden_noise.emplace(strategy_->get_model().opacity_raw(), 0, noise_rows, kHiddenOpacity);
                                RenderOutput rendered_timelapse_output;
                                lfs::core::Tensor timelapse_bg_image;
                                if (skybox_active() && skybox_ &&
                                    !(step_params.mask_mode == lfs::core::param::MaskMode::None &&
                                      step_params.use_alpha_as_mask && cam_to_use->has_alpha()) &&
                                    !(skybox_->is_closed_black() &&
                                      step_params.bg_color[0] == 0.0f && step_params.bg_color[1] == 0.0f &&
                                      step_params.bg_color[2] == 0.0f)) {
                                    skybox_->render(*cam_to_use, timelapse_bg_image);
                                }
                                if (step_params.gut) {
                                    rendered_timelapse_output = gsplat_infer(
                                        *training_ops_->gsplat, gsplat_saved_, *cam_to_use, strategy_->get_model(), background_,
                                        1.0f, step_params.mip_filter, GsplatRenderMode::RGB, timelapse_bg_image);
                                } else {
                                    rendered_timelapse_output = fast_infer(
                                        *training_ops_->fast, fast_saved_, *cam_to_use, strategy_->get_model(),
                                        background_, step_params.mip_filter, timelapse_bg_image);
                                }

                                // Get folder name to save in by stripping file extension
                                std::string folder_name = lfs::io::strip_extension(img_name);

                                auto output_path = params_.dataset.output_path / "timelapse" / folder_name;
                                lfs::core::native_fs::create_directories(output_path);

                                auto stamp = params_.include_provenance ? lfs::core::make_provenance_stamp()
                                                                        : lfs::core::make_minimal_provenance_stamp();
                                if (params_.include_provenance) {
                                    stamp.iteration = iter;
                                    const auto strategy = lfs::core::param::canonical_strategy_name(step_params.strategy);
                                    if (!strategy.empty())
                                        stamp.strategy = std::string(strategy);
                                }
                                lfs::core::image_io::save_image_async(output_path / std::format("{:06d}.jpg", iter),
                                                                      rendered_timelapse_output.image,
                                                                      lfs::core::provenance_to_json(stamp));
                            } else {
                                LOG_WARN("Timelapse image '{}' not found in dataset.", img_name);
                            }
                        }
                    }
                }

                // Python hook: post-step (after optimizer and side-effects)
                {
                    lfs::training::HookContext ctx{
                        .iteration = iter,
                        .loss = current_loss_.load(),
                        .num_gaussians = strategy_ ? reported_gaussian_count(strategy_->get_model()) : 0,
                        .is_refining = strategy_ ? strategy_->is_refining(iter) : false,
                        .trainer = this};
                    lfs::training::CommandCenter::instance().set_phase(lfs::training::TrainingPhase::SafeControl);
                    lfs::training::CommandCenter::instance().update_snapshot(
                        ctx, get_total_iterations(), is_paused_.load(), is_running_.load(), stop_requested_.load(),
                        lfs::training::TrainingPhase::SafeControl);
                    lfs::training::ControlBoundary::instance().notify(lfs::training::ControlHook::PostStep, ctx);
                }

                if (popspa_controller_.is_initialized())
                    consume_popspa_project_snapshot(iter);
                else
                    consume_requested_project_snapshot(iter);

                const auto project_hook =
                    getParams()
                        .save_project_at_iteration;
                if (!project_hook.empty() &&
                    project_hook.back() <=
                        static_cast<std::size_t>(
                            std::numeric_limits<int>::
                                max())) {
                    TrainerProjectSavePolicy policy;
                    std::optional<std::filesystem::path> bound;
                    {
                        std::lock_guard lock(project_snapshot_mutex_);
                        policy = trainer_project_save_policy_;
                        if (live_project_path_ && !live_project_path_->empty())
                            bound = *live_project_path_;
                    }
                    const int target =
                        static_cast<int>(
                            project_hook.front());
                    std::filesystem::path
                        project_hook_destination =
                            getParams()
                                .save_project_path;
                    if (project_hook_destination
                            .empty() &&
                        bound) {
                        project_hook_destination =
                            *bound;
                    }
                    const bool may_save_at_project_hook =
                        policy
                            .at_step_boundaries &&
                        !project_hook_destination
                             .empty();
                    if (!may_save_at_project_hook) {
                        if (int64_t{iter} + 1 == target ||
                            iter == target) {
                            LOG_DEBUG(
                                "Skipping save-project-at-iter project save at iteration {}: trainer-initiated saves are not authorized",
                                iter);
                        }
                    } else if (saves_standalone_projects()) {
                        // Standalone files are written in the background; the
                        // final iteration follows the terminal crop.
                        if (std::ranges::contains(project_hook, static_cast<size_t>(iter)) &&
                            iter != get_total_iterations())
                            save_standalone_project(iter);
                    } else {
                        if (!in_popspa &&
                            !(popspa_enabled() && target > get_regular_iterations()) &&
                            int64_t{iter} + 1 == target &&
                            !prepared_project_snapshot_) {
                            // Prepared again at the target if refused here.
                            prepare_project_snapshot_at_safe_point(
                                target,
                                project_hook_destination, {}, 0,
                                ProjectSnapshotWriteKind::Explicit, {}, 0,
                                /*retried_if_refused=*/true);
                        }
                        if (iter == target) {
                            // The explicit request consumed above may have started
                            // a writer. A CLI target names this exact iteration:
                            // drain that writer without abandoning pending requests
                            // before preparing the independent CLI capture.
                            if (in_popspa && project_writer_thread_.joinable())
                                project_writer_thread_.join();
                            if (!prepared_project_snapshot_) {
                                prepare_project_snapshot_at_safe_point(
                                    iter,
                                    project_hook_destination);
                            }
                            capture_project_snapshot_at_safe_point(
                                iter);
                        }
                    }
                }

                if (live_vram_profiler_enabled() && strategy_) {
                    record_splat_vram_breakdown(strategy_->get_model());
                    record_optimizer_vram_breakdown(gaussian_optimizer);
                    publish_training_state_ledger(strategy_->get_model(),
                                                  &gaussian_optimizer);
                    training_session_ops().sample_memory();
                }
                PerfBenchCollector::phase_mark(PerfBenchCollector::PhaseBoundary::StepEnd, iter);
                if (PerfBenchCollector::enabled() && strategy_) {
                    auto& bench = PerfBenchCollector::instance();
                    const auto ledger = compute_training_state_ledger(
                        strategy_->get_model(), &gaussian_optimizer);
                    bench.set_ledger(ledger);
                    bench.set_training_state_reserved_bytes(
                        compute_training_state_reserved_bytes(
                            strategy_->get_model(), &gaussian_optimizer));
                    bench.on_step_end(iter,
                                      current_loss_.load(),
                                      strategy_->get_model().size());
                }

                if (auto advanced = advance_popspa_boundaries(iter, stop_token); !advanced)
                    return std::move(advanced).error();

                // Return Continue if we should continue training
                if (iter < get_total_iterations() && !stop_requested_.load() && !stop_token.stop_requested()) {
                    return StepDisposition::Continue;
                } else {
                    return StepDisposition::Stop;
                }
            } catch (const lfs::Exception& e) {
                return e.error();
            } catch (const lfs::core::MemoryAllocationError& e) {
                return lfs::core::to_error(e.failure(), LFS_SOURCE_SITE_CURRENT());
            } catch (const std::exception& e) {
                return lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::Internal,
                    .domain = lfs::ErrorDomain::Training,
                    .user_message = "Training step failed.",
                    .detail = std::format("Training step failed: {}", e.what()),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
        }();

        if (!result) {
            const auto phase_name = [](const StepPhase phase) constexpr -> std::string_view {
                switch (phase) {
                case StepPhase::AcquireData: return "AcquireData";
                case StepPhase::Forward: return "Forward";
                case StepPhase::Loss: return "Loss";
                case StepPhase::Backward: return "Backward";
                case StepPhase::OptimizerCommit: return "OptimizerCommit";
                case StepPhase::RefinementCommit: return "RefinementCommit";
                case StepPhase::Publish: return "Publish";
                case StepPhase::TerminalCleanup: return "TerminalCleanup";
                }
                return "Unknown";
            };
            failed_step_ = MutationStamp{static_cast<std::uint64_t>(iter), mutation_epoch_,
                                         current_phase, persistent_commit, refine_undone};
            lfs::SmallFields fields;
            fields.add("iteration", static_cast<std::int64_t>(iter))
                .add("mutation_epoch", static_cast<std::int64_t>(mutation_epoch_))
                .add("step_phase", phase_name(current_phase))
                .add("persistent_commit", persistent_commit)
                .add("refine_undone", refine_undone);
            return std::move(result).error().with_context(
                "train_step", LFS_SOURCE_SITE_CURRENT(), std::move(fields));
        }
        return result;
    }

    EvalMetrics Trainer::evaluate_model(const int iteration, lfs::io::PipelinedImageLoader* image_loader,
                                        std::function<bool()> on_view_boundary) {
        // Evaluation runs between steps. Do not retain both full-frame sky targets across phases.
        skybox_bg_buffer_ = {};
        auto release_eval_sky = makeScopeGuard([this] { eval_skybox_bg_buffer_ = {}; });
        // The training cameras moved with the model; score the held-out views from where they fit it best. The fit works
        // on copies of the cameras, so only apply() and restore() need the viewer out.
        std::optional<RefittedCameraPoses> refit;
        if (pose_refinement_ && val_dataset_ && !params_.optimization.eval_all) {
            refit.emplace(held_out_pose_groups_, strategy_->get_model(), background_,
                          RefittedCameraPoses::Settings{
                              .resize_factor = params_.dataset.resize_factor,
                              .max_width = params_.dataset.max_width,
                              .lambda_dssim = params_.optimization.lambda_dssim,
                              .mip_filter = params_.optimization.mip_filter,
                              .mask_mode = params_.optimization.mask_mode,
                              .invert_masks = params_.optimization.invert_masks,
                              .mask_threshold = params_.optimization.mask_threshold,
                              .use_alpha_as_mask = params_.optimization.use_alpha_as_mask,
                              .skybox = (skybox_active() && skybox_)
                                            ? skybox_.get()
                                            : nullptr,
                              .couple_rigs = pose_refinement_->is_rig_coupled() || has_native_lens(val_dataset_->get_cameras()),
                              .shared_rho = pose_refinement_->shared_rho(),
                              .shared_trans = pose_refinement_->shared_trans(),
                              .input_lut = val_dataset_->get_input_lut(),
                          });
            std::unique_lock render_lock(render_mutex_);
            refit->apply();
            LOG_INFO("Refitted {} held-out cameras to the model before scoring them", held_out_pose_groups_.size());
        }
        auto restore_poses = makeScopeGuard([this, &refit] {
            if (refit) {
                std::unique_lock render_lock(render_mutex_);
                refit->restore();
            }
        });
        if (strategy_ && iteration > 0) {
            // All of this rewrites the model in place, so readers stay out as they do for an optimizer step.
            const std::unique_lock model_write_lock(model_access_mutex_);
            waitForModelReaders();
            auto& optimizer = strategy_->get_optimizer();
            settle_model();
            const bool planarity_gated_flatness =
                lidar_priors_active_ && lidar_priors_ && lidar_priors_->has_support_shell();
            enforce_model_flatness(
                strategy_->get_model(),
                effective_lidar_flatness_ratio(iteration, params_.optimization.max_flatness_ratio),
                planarity_gated_flatness ? &lidar_priors_->masks().flat_class : nullptr,
                planarity_gated_flatness);
            enforce_model_elongation(
                strategy_->get_model(), &optimizer,
                params_.optimization.max_elongation_ratio,
                nonplanar_min_thickness_ratio(
                    params_.optimization.max_elongation_ratio,
                    params_.optimization.max_flatness_ratio,
                    planarity_gated_flatness),
                planarity_gated_flatness ? &lidar_priors_->masks().planar_surfel : nullptr,
                planarity_gated_flatness);
            // Steps that could not do without an SH-rest gradient leave its buffer behind. After the last one nothing
            // reads it, so it need not take memory beside the evaluation; a later backward gets a zeroed one.
            if (iteration >= get_total_iterations()) {
                if (auto* const shN_state = optimizer.get_state_mutable(ParamType::ShN))
                    shN_state->grad = {};
            }
            recordParamsReady();
        }
        return evaluator_->evaluate(iteration, strategy_->get_model(), val_dataset_, background_, image_loader,
                                    std::move(on_view_boundary));
    }

    void Trainer::evaluate_at(const int iteration, const std::stop_token stop_token) {
        prepare_evaluation_workspaces();
        evaluator_->print_evaluation_header(iteration);
        lfs::diagnostics::VramProfiler::instance().mark("evaluation");
        eval_ppisp_applied_.store(0);
        eval_ppisp_exif_.store(0);
        eval_ppisp_nearest_.store(0);
        const auto evaluation_image_loader = getActiveImageLoader();
        evaluation_active_.store(true, std::memory_order_release);
        auto evaluation_guard = makeScopeGuard([this] {
            evaluation_active_.store(false, std::memory_order_release);
        });
        auto metrics = evaluate_model(iteration,
                                      evaluation_image_loader.get(),
                                      [this, iteration, stop_token] {
                                          return service_evaluation_controls(iteration, stop_token);
                                      });
        service_evaluation_controls(iteration, stop_token);
        if (metrics.cancelled) {
            LOG_INFO("Evaluation stopped at iteration {}", iteration);
            if (training_ops_ != nullptr && training_ops_->photometric != nullptr)
                training_ops_->photometric->shrink_to_required(photo_saved_);
            return;
        }
        if (!metrics.valid) {
            auto error = lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::Training,
                .user_message = "Evaluation produced no valid metrics.",
                .detail = std::format(
                    "Evaluation at iteration {} skipped every view or produced no valid metric values",
                    iteration),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
            LOG_ERROR("{}", lfs::format_for_developer(error));
            if (!deferred_evaluation_error_)
                deferred_evaluation_error_ = std::move(error);
        }
        if (PerfBenchCollector::enabled() && metrics.valid) {
            PerfBenchCollector::instance().set_psnr(metrics.psnr);
        }
        log_eval_appearance();
        LOG_INFO("{}", metrics.to_string());
        for (const auto& line : metrics.mask_set_summaries())
            LOG_INFO("{}", line);
        latest_evaluation_ = std::move(metrics);
        if (training_ops_ != nullptr && training_ops_->photometric != nullptr)
            training_ops_->photometric->shrink_to_required(photo_saved_);
    }

    lfs::Status Trainer::evaluate_current_model() {
        if (!evaluator_ || !evaluator_->is_enabled()) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::Training,
                .user_message = "Evaluation is not enabled.",
                .detail = "evaluate_current_model needs a trainer initialized with evaluation enabled",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        deferred_evaluation_error_.reset();
        evaluate_at(current_iteration_.load());
        evaluator_->save_report();
        if (deferred_evaluation_error_) {
            auto error = std::move(*deferred_evaluation_error_);
            deferred_evaluation_error_.reset();
            return lfs::Status::failure(std::move(error));
        }
        return {};
    }

    lfs::Status Trainer::train(std::stop_token stop_token) {
        // A failed evaluation is reported by the run that recorded it.
        deferred_evaluation_error_.reset();
        last_elongation_clamp_.reset();
        const std::uint64_t train_start_epoch = mutation_epoch_;
        int last_temporal_update = current_iteration_.load();
        StepPhase train_phase = StepPhase::AcquireData;
        const auto phase_name = [](const StepPhase phase) constexpr -> std::string_view {
            switch (phase) {
            case StepPhase::AcquireData: return "AcquireData";
            case StepPhase::Forward: return "Forward";
            case StepPhase::Loss: return "Loss";
            case StepPhase::Backward: return "Backward";
            case StepPhase::OptimizerCommit: return "OptimizerCommit";
            case StepPhase::RefinementCommit: return "RefinementCommit";
            case StepPhase::Publish: return "Publish";
            case StepPhase::TerminalCleanup: return "TerminalCleanup";
            }
            return "Unknown";
        };
        const auto attach_train_stamp = [this, &train_phase, &phase_name,
                                         train_start_epoch](lfs::Error error) -> lfs::Error {
            lfs::SmallFields fields;
            fields.add("iteration", static_cast<std::int64_t>(current_iteration_.load()))
                .add("mutation_epoch", static_cast<std::int64_t>(mutation_epoch_))
                .add("step_phase", phase_name(train_phase))
                .add("persistent_commit", mutation_epoch_ != train_start_epoch);
            return std::move(error).with_context(
                "train", LFS_SOURCE_SITE_CURRENT(), std::move(fields));
        };

        // Check if initialized
        if (!initialized_.load()) {
            return lfs::Status::failure(attach_train_stamp(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::Training,
                .user_message = "Trainer not initialized. Call initialize() before train().",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            })));
        }

        if (const auto warning = params_.mrnf_iteration_warning())
            LOG_WARN("{}", *warning);

        // Session colors park a finished run's moments on the host, and a failed return leaves them there.
        if (auto& optimizer = strategy_->get_optimizer(); optimizer.moments_on_host()) {
            try {
                optimizer.move_moments_to(lfs::core::Device::GPU);
            } catch (const std::exception& e) {
                return lfs::Status::failure(attach_train_stamp(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::ResourceExhausted,
                    .domain = lfs::ErrorDomain::Training,
                    .user_message = "The optimizer's moments are on the host and could not return to the device.",
                    .detail = e.what(),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                })));
            }
        }
        if (params_.temporal_training && !temporal_range_) {
            return lfs::Status::failure(attach_train_stamp(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::Training,
                .user_message = "Temporal training requires initialized motion and capture camera timestamps",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            })));
        }

        // Recover the fixed support from the original reconstruction on resume.
        // The fitted Gaussian centers would feed opacity errors back into the prior.
        if (skybox_active() && skybox_ && !skybox_->has_sfm_support() && current_iteration_.load() > 0 &&
            eligible_for_sfm_support()) {
            if (const auto cloud = sfm_support_cloud(scene_, params_)) {
                const auto& cameras = train_dataset_->get_cameras();
                const size_t refinement_horizon = static_cast<size_t>(
                    std::max(0, std::min<int>(static_cast<int>(params_.optimization.iterations),
                                              static_cast<int>(params_.optimization.stop_refine))));
                // The restored residual keeps the domain it was trained in, whatever the support decides now.
                set_sfm_support_from_cloud(*skybox_, cameras, *cloud, refinement_horizon,
                                           eligible_for_sfm_seed_rejection(), sky_capture_radius_);
                if (skybox_->has_sfm_support()) {
                    skybox_disable_nullspace_reg_ = true;
                    skybox_->build_multiview_thumbs(cameras, sky_source_masks(params_.optimization));
                } else {
                    skybox_->clear_multiview_thumbs();
                }
            } else {
                LOG_WARN("Original SfM support unavailable on resume, retaining the saved directional prior");
            }
        }

        // An existing --save-project-at-iter file fails the run before it trains.
        if (saves_standalone_projects()) {
            bool saves_at_steps = false;
            {
                std::lock_guard lock(project_snapshot_mutex_);
                saves_at_steps = trainer_project_save_policy_.at_step_boundaries;
            }
            for (const auto iteration : params_.save_project_at_iteration) {
                const auto step = static_cast<int>(iteration);
                if (!saves_at_steps || step <= current_iteration_.load())
                    continue;
                if (const auto path = standalone_project_path(step); lfs::core::native_fs::exists(path)) {
                    return lfs::Status::failure(attach_train_stamp(lfs::make_error(lfs::ErrorInit{
                        .code = lfs::ErrorCode::AlreadyExists,
                        .domain = lfs::ErrorDomain::IO,
                        .user_message = "A --save-project-at-iter project file already exists.",
                        .detail = std::format("Iteration {} saves to '{}', which already exists", step,
                                              lfs::core::path_to_utf8(path)),
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    })));
                }
            }
        }
        empty_ignore_mask_warned_ = false;
        pending_snapshot_finish_reason_ =
            lfs::io::project::TrainingFinishReason::None;
        ready_to_start_ = false; // Reset the flag
        lfs::training::CommandCenter::instance().set_phase(lfs::training::TrainingPhase::SafeControl);

        ready_to_start_ = true; // Skip GUI wait for now

        {
            std::lock_guard<std::mutex> lock(params_mutex_);
            is_running_ = true; // Active setParams() calls queue from this point onward.
        }
        apply_pending_params_at_safe_point();
        lfs::diagnostics::VramProfiler::instance().mark("training_start");
        if (PerfBenchCollector::enabled()) {
            PerfBenchCollector::instance().on_training_start(get_total_iterations());
        }
        // A preinitialized headless trainer can run in the visualizer DLL on Windows.
        // Acquire the cache in the module that executes the training loop.
        auto& cache_loader = lfs::io::CacheLoader::getInstance(params_.dataset.loading_params.use_cpu_memory);
        std::optional<lfs::Error> terminal_error;
        const auto append_terminal_error = [&terminal_error](lfs::Error error) {
            if (terminal_error) {
                terminal_error = std::move(*terminal_error).with_suppressed(std::move(error));
            } else {
                terminal_error = std::move(error);
            }
        };

        try {
            cache_loader.reset_cache();
            cache_loader.update_cache_params(params_.dataset.loading_params.use_cpu_memory,
                                             train_dataset_size_,
                                             params_.dataset.loading_params.min_cpu_free_GB,
                                             params_.dataset.loading_params.min_cpu_free_memory_ratio,
                                             params_.dataset.loading_params.print_cache_status,
                                             params_.dataset.loading_params.print_status_freq_num);

            // Notify Python control layer that training is starting
            {
                lfs::training::HookContext ctx{
                    .iteration = 0,
                    .loss = current_loss_.load(),
                    .num_gaussians = strategy_ ? reported_gaussian_count(strategy_->get_model()) : 0,
                    .is_refining = strategy_ ? strategy_->is_refining(0) : false,
                    .trainer = this};
                lfs::training::CommandCenter::instance().set_phase(lfs::training::TrainingPhase::SafeControl);
                lfs::training::CommandCenter::instance().update_snapshot(
                    ctx, get_total_iterations(), is_paused_.load(), is_running_.load(), stop_requested_.load(),
                    lfs::training::TrainingPhase::SafeControl);
                lfs::training::ControlBoundary::instance().notify(lfs::training::ControlHook::TrainingStart, ctx);
            }

            std::optional<lfs::core::TensorWorkQueue::Scope> stream_guard;
            if (training_queue_) {
                stream_guard.emplace(*training_queue_);
                // initialize() ran on another thread; order all of its GPU work
                // before the first training kernel.
                lfs::core::TensorCompletion completion;
                completion.include(lfs::core::default_gpu_backend());
                completion.wait();
            }

            // Default MRNF regularizers whose gradient this rasterizer does not have are left out, not refused.
            if (const auto* const fast = training_ops_->fast;
                fast && !params_.optimization.gut && core::param::is_mrnf_strategy(params_.optimization.strategy)) {
                std::string omitted;
                const auto omit = [&omitted](const float weight, const bool supported, const std::string_view option) {
                    if (weight > 0.0f && !supported)
                        std::format_to(std::back_inserter(omitted), "{}{}", omitted.empty() ? "" : ", ", option);
                };
                const auto& opt = params_.optimization;
                omit(opt.vis_opacity_entropy_reg, fast->opacity_entropy, "vis_opacity_entropy_reg");
                if (opt.bg_mode == core::param::BackgroundMode::Skysphere)
                    omit(opt.sky_nullspace_reg, fast->sky_nullspace, "sky_nullspace_reg");
                omit(opt.depth_coherence_reg, fast->depth_coherence, "depth_coherence_reg");
                if (!omitted.empty())
                    LOG_WARN("{} training runs without: {}", core::gpu_backend_name(training_ops_->backend), omitted);
            }

            // Start from current_iteration_ (allows resume from checkpoint)
            int64_t next_iter = next_training_iteration(current_iteration_.load());

            // Slim GPU prefetch ring: compact 8-bit JPEG datasets decode on CPU
            // threads with zero GPU codec overhead; high-res/16-bit/sidecar
            // datasets keep nvImageCodec with a slim ring.
            lfs::io::PipelinedLoaderConfig pipelined_config;
            pipelined_config.backend = training_ops_->backend;
            pipelined_config.jpeg_batch_size = JPEG_HOT_DECODER_POOL_SIZE;
            pipelined_config.prefetch_count = 3;
            pipelined_config.output_queue_size = 1;
            pipelined_config.io_threads = 2;
            pipelined_config.use_16bit_color = params_.dataset.loading_params.use_16bit_color;

            // Non-JPEG images (PNG, WebP) need CPU decoding - use more threads until cache warms.
            // Without CUDA every image decodes on the CPU.
            constexpr size_t MIN_COLD_THREADS = 4;
            constexpr size_t COLD_PREFETCH_COUNT = 16;
            const float non_jpeg_ratio = train_dataset_->get_non_jpeg_ratio();
            const bool cpu_decode = !lfs::io::PipelinedImageLoader::decodes_on_gpu(pipelined_config.backend);
            if (cpu_decode || non_jpeg_ratio > NON_JPEG_THRESHOLD) {
                const size_t cold_threads = std::max(MIN_COLD_THREADS,
                                                     static_cast<size_t>(std::thread::hardware_concurrency() / 2));
                pipelined_config.cold_process_threads = cold_threads;
                pipelined_config.prefetch_count = COLD_PREFETCH_COUNT;
                if (cpu_decode)
                    pipelined_config.output_queue_size = 4;
                LOG_INFO("{} images decode on the CPU, using {} cold threads",
                         cpu_decode ? std::string("All") : std::format("{:.0f}% non-JPEG", non_jpeg_ratio * 100.0f),
                         cold_threads);
            }

            const bool alpha_available = scene_ && scene_->imagesHaveAlpha();
            PipelinedAuxiliaryImageConfig aux_pipeline_config;
            if (params_.optimization.use_depth_loss &&
                !depth_prior_mode_supported(params_.optimization.depth_loss_mode)) {
                LOG_WARN("Unknown depth loss mode '{}'; disabling depth loss",
                         params_.optimization.depth_loss_mode);
                params_.optimization.use_depth_loss = false;
            }
            const bool want_depth_priors = training_depth_priors_enabled(params_.optimization);
            const bool want_normal_priors = training_normal_priors_enabled(params_.optimization);
            initialize_lidar_priors(want_depth_priors, want_normal_priors);
            evaluate_lidar_enclosure_switch();
            assert(params_.optimization.bg_mode != lfs::core::param::BackgroundMode::Skysphere ||
                   skybox_active() || lidar_enclosed_random_bg_.load(std::memory_order_acquire));

            using CameraSpan = std::span<const std::shared_ptr<lfs::core::Camera>>;
            std::vector<std::shared_ptr<lfs::core::Camera>> training_photographs_vec;
            if (want_depth_priors || want_normal_priors) {
                const auto training_photographs = prepare_training_prior_maps(
                    params_, train_dataset_->get_cameras(),
                    val_dataset_ ? CameraSpan(val_dataset_->get_cameras()) : CameraSpan{},
                    scene_->getAllCameras());
                if (!training_photographs)
                    return lfs::Status::failure(training_photographs.error());
                training_photographs_vec = *training_photographs;
            }
            size_t sidecar_depth_cameras = 0;
            size_t sidecar_normal_cameras = 0;
            if (want_depth_priors || want_normal_priors) {
                for (const auto& cam : train_dataset_->get_cameras()) {
                    if (cam->has_depth())
                        ++sidecar_depth_cameras;
                    if (cam->has_normal())
                        ++sidecar_normal_cameras;
                }
            }
            aux_pipeline_config.load_depths =
                want_depth_priors && (!lidar_priors_active_ || sidecar_depth_cameras > 0);
            aux_pipeline_config.load_normals =
                want_normal_priors && (!lidar_priors_active_ || sidecar_normal_cameras > 0);
            if (aux_pipeline_config.load_depths) {
                if (lidar_priors_active_) {
                    LOG_INFO("LiDAR + monocular blind-spot depth fusion enabled ({}/{} training cameras have depth maps)",
                             sidecar_depth_cameras, train_dataset_->get_cameras().size());
                } else {
                    size_t cameras_with_depth = sidecar_depth_cameras;
                    LOG_INFO("Depth loss enabled (mode={}, weight={}, exponential decay to {:.0f}% by end of training)",
                             is_metric_depth_mode(params_.optimization.depth_loss_mode)
                                 ? "metric"
                                 : depth_prior_name(depth_prior_from_mode(params_.optimization.depth_loss_mode)),
                             params_.optimization.depth_loss_weight,
                             kDepthLossFinalScale * 100.0f);
                    if (cameras_with_depth == 0) {
                        LOG_WARN("Depth loss is enabled but none of the {} training cameras has a depth map — "
                                 "the depth loss will be inactive. Depth files go in <dataset>/depths (or depth/) "
                                 "named like the image or sharing its trailing frame number.",
                                 train_dataset_->get_cameras().size());
                    } else {
                        LOG_INFO("Depth maps available for {}/{} training cameras",
                                 cameras_with_depth, train_dataset_->get_cameras().size());
                        if (!is_metric_depth_mode(params_.optimization.depth_loss_mode)) {
                            fitDepthAnchors(cameras_with_depth);
                        } else {
                            size_t integer_depth_maps = 0;
                            for (const auto& cam : train_dataset_->get_cameras()) {
                                if (cam && cam->has_depth() && cam->depth_prior_quantization_step() > 0.0f) {
                                    ++integer_depth_maps;
                                }
                            }
                            if (integer_depth_maps > 0) {
                                LOG_WARN("Metric depth mode: skipping {}/{} integer-encoded depth maps "
                                         "(normalized [0, 1] PNG/JPG cannot be interpreted as meters; supply "
                                         "float TIFF metric depth maps or use depth_loss_mode='ssi')",
                                         integer_depth_maps, cameras_with_depth);
                                if (integer_depth_maps == cameras_with_depth) {
                                    aux_pipeline_config.load_depths = false;
                                }
                            }
                        }
                    }
                }
            }
            if (aux_pipeline_config.load_normals) {
                normal_prior_flip_yz_ = false;
                normal_prior_world_space_ = false;
                normal_prior_srgb_ = false;
                normal_prior_world_rotation_ = {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
                normal_prior_usable_ = true;
                std::vector<const lfs::core::Camera*> normal_cameras;
                for (const auto& cam : training_photographs_vec) {
                    if (cam->has_normal()) {
                        normal_cameras.push_back(cam.get());
                    }
                }
                LOG_INFO("Normal loss enabled (weight={}, space={})",
                         params_.optimization.normal_loss_weight,
                         lfs::core::param::normal_loss_space_name(params_.optimization.normal_loss_space));
                if (normal_cameras.empty()) {
                    LOG_WARN("Normal loss is enabled but none of the {} training cameras has a normal map — "
                             "the normal loss will be inactive. Normal files go in <dataset>/normals (or normal/) "
                             "named like the image or sharing its trailing frame number.",
                             train_dataset_->get_cameras().size());
                } else {
                    LOG_INFO("Normal maps available for {}/{} training cameras",
                             normal_cameras.size(), training_photographs_vec.size());

                    lfs::core::push_gpu_range("resolve_normal_prior_convention");
                    const auto normal_resolve_start = std::chrono::steady_clock::now();
                    const auto convention = resolve_normal_prior_convention(
                        normal_cameras, params_.optimization.normal_loss_space);
                    const auto normal_resolve_ms = std::chrono::duration<double, std::milli>(
                                                       std::chrono::steady_clock::now() - normal_resolve_start)
                                                       .count();
                    lfs::core::pop_gpu_range();
                    LOG_INFO("Normal priors: convention resolve {:.1f} ms", normal_resolve_ms);
                    normal_prior_usable_ = convention.usable;
                    normal_prior_flip_yz_ = convention.flip_yz;
                    normal_prior_world_space_ = convention.world_space;
                    normal_prior_srgb_ = convention.srgb;
                    normal_prior_world_rotation_ = convention.world_rotation;
                    if (convention.usable) {
                        LOG_INFO("Normal priors resolved as {} ({} encoding, visibility consistency {:.3f}, space='{}')",
                                 convention.description,
                                 convention.srgb ? "sRGB" : "linear",
                                 convention.score,
                                 lfs::core::param::normal_loss_space_name(params_.optimization.normal_loss_space));
                        if (convention.score >= 0.0f && convention.score < 0.9f) {
                            LOG_WARN("Normal prior visibility consistency is only {:.3f} — the forced "
                                     "convention '{}' may not match the data",
                                     convention.score,
                                     lfs::core::param::normal_loss_space_name(params_.optimization.normal_loss_space));
                        }
                    } else {
                        LOG_WARN("Normal prior convention could not be resolved ({}; best visibility "
                                 "consistency {:.3f}, space='{}') — normal loss disabled",
                                 convention.description, convention.score,
                                 lfs::core::param::normal_loss_space_name(params_.optimization.normal_loss_space));
                    }
                }
                aux_pipeline_config.load_normals = normal_prior_usable_;
                aux_pipeline_config.normal_flip_yz = normal_prior_flip_yz_;
                aux_pipeline_config.normal_world_space = normal_prior_world_space_;
                aux_pipeline_config.normal_srgb = normal_prior_srgb_;
                aux_pipeline_config.normal_world_rotation = normal_prior_world_rotation_;
                auto& rotations = aux_pipeline_config.normal_rotation_by_source;
                rotations.reserve(train_dataset_->get_cameras().size());
                for (const auto& camera : train_dataset_->get_cameras())
                    rotations.push_back(normal_prior_rotation(*camera, normal_prior_world_space_, normal_prior_world_rotation_));
            }
            if (evaluator_) {
                evaluator_->set_normal_prior_decode({
                    .srgb = normal_prior_srgb_,
                    .flip_yz = normal_prior_flip_yz_,
                    .world_space = normal_prior_world_space_,
                    .world_rotation = normal_prior_world_rotation_,
                });
            }
            if (params_.optimization.mask_mode != lfs::core::param::MaskMode::None) {
                if (auto refreshed = refresh_masks_from_dataset(); !refreshed) {
                    LOG_WARN("Mask refresh before training run reported: {}", refreshed.error().user_message());
                }
                aux_pipeline_config.fill_masked_rgb = fills_masked_rgb(params_.optimization.mask_mode);
                aux_pipeline_config.mask_keep_high_band =
                    mask_sampling_for(params_.optimization.mask_mode) == lfs::core::MaskSampling::ThreeClass;
                aux_pipeline_config.invert_masks = training_inverts_masks(
                    params_.optimization.mask_mode,
                    params_.optimization.invert_masks);
                aux_pipeline_config.mask_threshold = params_.optimization.mask_threshold;
                aux_pipeline_config.mask_mode = params_.optimization.mask_mode;
                if (!binarizes_mask(params_.optimization.mask_mode, params_.optimization.mask_threshold)) {
                    aux_pipeline_config.mask_threshold = 0.0f;
                }
                if (params_.optimization.use_alpha_as_mask && alpha_available) {
                    aux_pipeline_config.use_alpha_as_mask = true;
                    aux_pipeline_config.load_masks = true;
                    LOG_INFO("Alpha-as-mask enabled (invert={}, threshold={})",
                             aux_pipeline_config.invert_masks, aux_pipeline_config.mask_threshold);
                } else {
                    aux_pipeline_config.load_masks = true;
                    LOG_INFO("Mask file loading enabled (invert={}, threshold={})",
                             aux_pipeline_config.invert_masks, aux_pipeline_config.mask_threshold);
                }
            }
            // Without a mask mode the alpha channel is the image's transparency: the target shows the training
            // background where the image is transparent, exactly like the render does.
            composite_target_alpha_ = params_.optimization.mask_mode == lfs::core::param::MaskMode::None &&
                                      params_.optimization.use_alpha_as_mask && alpha_available;
            if (composite_target_alpha_) {
                aux_pipeline_config.alpha_is_transparency = true;
                aux_pipeline_config.use_alpha_as_mask = true;
                aux_pipeline_config.invert_masks = false;
                aux_pipeline_config.mask_threshold = 0.0f;
                LOG_INFO("Images carry alpha: targets are composited over the training background");
            }
            evaluate_solid_bg_hole_sealing();

            if (aux_pipeline_config.load_depths || aux_pipeline_config.load_normals) {
                const size_t total_iters = static_cast<size_t>(std::max(1, get_total_iterations()));
                const float total_f = static_cast<float>(total_iters);
                aux_pipeline_config.prior_initial_iter =
                    static_cast<size_t>(std::max(0, current_iteration_.load()));
                if (aux_pipeline_config.load_normals) {
                    const size_t normal_start =
                        params_.optimization.normal_start_fraction >= 1.0f
                            ? total_iters
                            : static_cast<size_t>(
                                  std::max(0, static_cast<int>(params_.optimization.normal_start_fraction * total_f)));
                    const size_t normal_end =
                        params_.optimization.normal_end_fraction >= 1.0f
                            ? 0
                            : static_cast<size_t>(
                                  std::max(1, static_cast<int>(std::ceil(params_.optimization.normal_end_fraction * total_f))));
                    aux_pipeline_config.normal_start_iter = normal_start;
                    aux_pipeline_config.normal_end_iter = normal_end;
                }
                if (lidar_priors_active_) {
                    const size_t prior_end = std::max<size_t>(1, (total_iters * 45) / 100);
                    aux_pipeline_config.depth_stride = static_cast<size_t>(kLidarPriorStride);
                    aux_pipeline_config.depth_end_iter = prior_end;
                    aux_pipeline_config.normal_stride = static_cast<size_t>(kLidarPriorStride);
                    const size_t n_train_views = train_dataset_ ? train_dataset_->size() : 0;
                    if (n_train_views > 0) {
                        const double expected_depth_visits =
                            static_cast<double>(prior_end) /
                            (static_cast<double>(kLidarPriorStride) * static_cast<double>(n_train_views));
                        if (expected_depth_visits <= 1.2) {
                            aux_pipeline_config.skip_sidecar_cache = true;
                            LOG_INFO("Skipping depth/normal sidecar cache re-encoding "
                                     "(expected {:.2f} visits/view across {} views)",
                                     expected_depth_visits, n_train_views);
                        }
                    }
                }
            }

            if (aux_pipeline_config.load_depths || aux_pipeline_config.load_normals) {
                const bool strided_lidar_sidecars =
                    lidar_priors_active_ && aux_pipeline_config.depth_stride > 1;
                const size_t sidecar_cold_limit = strided_lidar_sidecars ? 6 : 8;
                const size_t sidecar_prefetch_count = strided_lidar_sidecars ? 6 : 16;
                const size_t hw_threads = std::max<size_t>(1, std::thread::hardware_concurrency());
                const size_t sidecar_cold_threads =
                    std::max<size_t>(2, std::min(hw_threads / 2, sidecar_cold_limit));
                pipelined_config.io_threads = std::max<size_t>(pipelined_config.io_threads, 4);
                if (pipelined_config.cold_process_threads < sidecar_cold_threads) {
                    LOG_INFO("Depth/normal sidecars active, using {} cold threads", sidecar_cold_threads);
                    pipelined_config.cold_process_threads = sidecar_cold_threads;
                }
                if (pipelined_config.prefetch_count < sidecar_prefetch_count) {
                    LOG_INFO("Depth/normal sidecars active, increasing prefetch {} -> {}",
                             pipelined_config.prefetch_count,
                             sidecar_prefetch_count);
                    pipelined_config.prefetch_count = sidecar_prefetch_count;
                    pipelined_config.jpeg_batch_size = std::min(
                        pipelined_config.jpeg_batch_size,
                        std::max<size_t>(1, pipelined_config.prefetch_count));
                }
            }

            const bool uses_sidecars =
                aux_pipeline_config.load_masks || aux_pipeline_config.use_alpha_as_mask ||
                aux_pipeline_config.load_depths || aux_pipeline_config.load_normals;
            pipelined_config.use_gpu_jpeg_decode = dataset_wants_gpu_jpeg_decode(
                train_dataset_->get_cameras(),
                pipelined_config.use_16bit_color,
                uses_sidecars,
                params_.optimization.undistort,
                params_.dataset.loading_params.sharpen.enabled() || train_dataset_->get_input_lut());
            if (!pipelined_config.use_gpu_jpeg_decode && non_jpeg_ratio <= NON_JPEG_THRESHOLD) {
                pipelined_config.cold_process_threads = std::max(
                    pipelined_config.cold_process_threads, MIN_COLD_THREADS);
                pipelined_config.prefetch_count = std::max<size_t>(pipelined_config.prefetch_count, 4);
                pipelined_config.output_queue_size = std::max<size_t>(pipelined_config.output_queue_size, 2);
                LOG_INFO("Using CPU JPEG decode ({} threads) for compact 8-bit dataset",
                         pipelined_config.cold_process_threads);
            }

            // PNG and WebP masks decode on the cold threads; tunePipelinedLoaderConfig bounds the count.
            if (aux_pipeline_config.load_masks && has_non_jpeg_mask_files(*train_dataset_)) {
                pipelined_config.cold_process_threads = std::max(
                    pipelined_config.cold_process_threads, MIN_COLD_THREADS);
            }

            pipelined_config = tunePipelinedLoaderConfig(
                pipelined_config, train_dataset_, aux_pipeline_config);
            // Decoders warmed for another pool size (or unused on CPU-decode runs) would only hold VRAM.
            if (!pipelined_config.use_gpu_jpeg_decode ||
                pipelined_config.decoder_pool_size != JPEG_HOT_DECODER_POOL_SIZE)
                image_decoder_warmup_ = {};

            // Keep the camera stream deterministic across runs, frames, and
            // checkpoint resume using the configured dataset/dataloader seed.
            const std::uint64_t dataloader_seed =
                static_cast<std::uint64_t>(std::max(0, params_.dataset.dataloader_seed));
            LOG_INFO("Training dataloader seed: {}", dataloader_seed);
            std::shared_ptr<const std::vector<std::vector<size_t>>> camera_groups;
            std::vector<double> capture_times;
            if (temporal_range_) {
                std::map<double, std::vector<size_t>> by_time;
                for (size_t i = 0; i < train_dataset_->size(); ++i) {
                    auto seconds = core::temporalObservationTime(train_dataset_->get_camera(i));
                    if (!seconds)
                        return lfs::Status::failure(attach_train_stamp(std::move(seconds.error())));
                    by_time[*seconds].push_back(i);
                }
                if (by_time.size() < 2)
                    return lfs::Status::failure(attach_train_stamp(lfs::make_error({
                        .code = lfs::ErrorCode::FailedPrecondition,
                        .domain = lfs::ErrorDomain::Training,
                        .user_message = "Temporal training requires at least two observation times",
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    })));
                temporal_range_ = core::TemporalSplatTimeRange{by_time.begin()->first, by_time.rbegin()->first};
                auto groups = std::make_shared<std::vector<std::vector<size_t>>>();
                groups->reserve(by_time.size());
                capture_times.reserve(by_time.size());
                for (auto& entry : by_time) {
                    capture_times.push_back(entry.first);
                    groups->push_back(std::move(entry.second));
                }
                LOG_INFO("Temporal training: {} synchronized groups, {} camera observations",
                         groups->size(), train_dataset_->size());
                camera_groups = std::move(groups);
            }
            {
                std::lock_guard lock(params_mutex_);
                mask_preprocessing_active_ = true;
            }
            auto mask_preprocessing_guard = makeScopeGuard([this]() {
                std::lock_guard lock(params_mutex_);
                mask_preprocessing_active_ = false;
            });
            const std::vector<size_t> drawn_views = drawn_training_views();
            // The photos of a clip show other content at every moment, so their losses do not compare.
            if (!camera_groups)
                start_camera_outlier_detection(drawn_views);
            coarse_phase_active_ = false;
            coarse_curriculum_allowed_for_run_ =
                !temporal_range_ && !lidar_priors_active_ && !skybox_active() && parent_charts_.empty();
            if (lfs::core::param::SchedulePolicy(params_.optimization).fast && !coarse_curriculum_allowed_for_run_)
                LOG_INFO("Coarse-to-fine curriculum is off for this run: clips, LiDAR priors, a skybox and photographs "
                         "split into views train at full resolution");
            auto train_dataloader = create_infinite_pipelined_dataloader(
                train_dataset_,
                pipelined_config,
                aux_pipeline_config,
                dataloader_seed,
                static_cast<size_t>(next_iter - 1),
                camera_groups,
                drawn_views);
            auto active_image_loader_guard = makeScopeGuard([this]() {
                clearActiveImageLoader();
            });
            image_decoder_warmup_ = {};
            updateGTLoadConfigSnapshot();
            setActiveImageLoader(train_dataloader->get_loader_shared());
            strategy_->set_image_loader(train_dataloader->get_loader());

            // PipelinedDataLoader prefetched its initial batch in the constructor.
            // Do not reset it here: reset() clears those requests and immediately
            // refills the queue, producing avoidable startup cancellations.

            LOG_DEBUG("Starting training iterations");
            if (progress_) {
                const int total = get_total_iterations();
                const int iter = next_iter < total ? static_cast<int>(next_iter)
                                                   : std::min(current_iteration_.load(), total);
                progress_->update(
                    iter,
                    current_loss_.load(),
                    static_cast<int>(reported_gaussian_count(strategy_->get_model())),
                    get_progress_phase(iter));
            }
            bool logged_epoch2_loader_cache = false;
            const size_t epoch2_loader_sample_count =
                train_dataset_ ? train_dataset_->size() * size_t{2} : size_t{0};
            std::optional<POPSpaPhase> popspa_sampler_phase;
            // Leave every complete permutation intact. Only prioritize a partial
            // second pass (1 < T / N < 2), where deciding which views receive a
            // second visit avoids starving hard views without overfitting late
            // remainders on converged multi-epoch captures.
            const size_t horizon = static_cast<size_t>(get_regular_iterations());
            const size_t views = train_dataset_->size();
            const size_t tail = views ? horizon % views : 0;
            const size_t coverage = horizon - tail;
            bool prioritize_tail = tail && coverage == views && next_iter == 1 && !camera_groups && drawn_views.empty() &&
                                   core::param::is_mrnf_strategy(params_.optimization.strategy) &&
                                   !params_.optimization.ppisp_use_controller &&
                                   !params_.optimization.use_lidar_priors &&
                                   photograph_sampler(*train_dataset_, dataloader_seed, 0).size() == views;
            const auto popspa_project_hook = getParams().save_project_at_iteration;
            unsigned oom_steps_in_a_row = 0;
            CameraBatch camera_batch;
            size_t committed_temporal_views = 0;
            size_t committed_temporal_steps = 0;
            double batch_training_ms = 0.0;
            double batch_wait_ms = 0.0;
            bool retired_lidar_early_fusion = false;
            bool retired_normal_supervision = false;
            bool retired_lidar_transient_evidence = false;
            while (next_iter <= get_total_iterations() ||
                   (popspa_enabled() && (!popspa_controller_.is_initialized() ||
                                         popspa_controller_.phase() != POPSpaPhase::Complete))) {
                if (stop_token.stop_requested() || stop_requested_.load())
                    break;
                if (auto advanced = advance_popspa_boundaries(static_cast<int>(next_iter - 1), stop_token); !advanced) {
                    terminal_error = std::move(advanced).error();
                    break;
                }
                if (next_iter > get_total_iterations() || stop_token.stop_requested() || stop_requested_.load())
                    break;
                const int iter = static_cast<int>(next_iter);
                lfs::core::Tensor::set_memory_pool_iteration(iter);
                {
                    bool retired_phase_buffers = false;
                    if (!retired_lidar_early_fusion && lidar_priors_active_ && !lidar_depth_prior_active(iter)) {
                        lidar_fused_depth_buffer_ = {};
                        lidar_fused_depth_weight_ = {};
                        retired_lidar_early_fusion = true;
                        retired_phase_buffers = true;
                    }
                    if (!retired_normal_supervision) {
                        const auto& opt = params_.optimization;
                        const bool normal_ended =
                            opt.use_normal_loss &&
                            opt.normal_start_fraction != 1.0f &&
                            opt.normal_end_fraction < 1.0f &&
                            static_cast<float>(iter) >=
                                opt.normal_end_fraction *
                                    static_cast<float>(std::max(1, opt.resolved_total_iterations()));
                        if (normal_ended) {
                            lidar_normal_buffer_ = {};
                            lidar_normal_conf_buffer_ = {};
                            lidar_fused_normal_buffer_ = {};
                            lidar_fused_normal_weight_ = {};
                            normal_loss_grad_ = {};
                            normal_loss_partials_ = {};
                            normal_loss_scalar_ = {};
                            normal_consistency_scalar_ = {};
                            normal_consistency_partials_ = {};
                            normal_prior_depth_scalar_ = {};
                            if (training_ops_->fast)
                                training_ops_->fast->release_caches(fast_saved_);
                            if (!cropbox_) {
                                roi_camera_rays_ = {};
                            }
                            retired_normal_supervision = true;
                            retired_phase_buffers = true;
                        }
                    }
                    if (!retired_lidar_transient_evidence && lidar_priors_active_ &&
                        lidar_priors_ && iter > 6000) {
                        lidar_priors_->ops().release_transients(lidar_priors_->state());
                        retired_lidar_transient_evidence = true;
                        retired_phase_buffers = true;
                    }
                    if (retired_phase_buffers) {
                        lfs::core::Tensor::trim_memory_pool_if_reserved_unused_exceeds(16ULL << 20);
                    }
                }
                // The regular-phase save consumes the initially reserved UUID.
                // Reserve another outside the optimizer safe point for a CLI
                // snapshot inside POPSpa. Its layout is prepared after this step,
                // since intervening POPSpa boundaries can compact the model.
                if (std::ranges::contains(popspa_project_hook, static_cast<size_t>(iter)) && popspa_enabled() &&
                    !saves_standalone_projects()) {
                    bool needs_reservation = false;
                    {
                        std::lock_guard lock(project_snapshot_mutex_);
                        needs_reservation = !popspa_cli_project_chapters_;
                    }
                    if (needs_reservation) {
                        auto chapters = reserve_project_snapshot_chapters();
                        if (!chapters) {
                            terminal_error = std::move(chapters).error();
                            break;
                        }
                        std::lock_guard lock(project_snapshot_mutex_);
                        if (!popspa_cli_project_chapters_)
                            popspa_cli_project_chapters_ = std::move(*chapters);
                    }
                }
                if (prioritize_tail && static_cast<size_t>(iter) == coverage + 1) {
                    prioritize_tail = false;
                    if (const auto heatmap = getCameraLossHeatmap()) {
                        // One readback at the pass boundary, before regularizers
                        // unrelated to image quality enter the training loss.
                        const auto records = heatmap->read_losses();
                        std::vector<float> losses(views);
                        for (size_t i = 0; i < views; ++i) {
                            const auto slot = heatmap->uid_to_slot.find(train_dataset_->get_camera(i)->uid());
                            if (slot != heatmap->uid_to_slot.end())
                                losses[i] = records[slot->second].ema;
                        }
                        auto draws = residual_draws(losses, tail, dataloader_seed + coverage);
                        if (!draws.empty()) {
                            LOG_INFO("MRNF sampling {} repeat views after {} uniform draws", draws.size(), coverage);
                            train_dataloader->restart(InfiniteRandomSampler(std::move(draws), dataloader_seed + coverage + 1, 0));
                        }
                    }
                }
                if (popspa_optimizing() && popspa_sampler_phase != popspa_controller_.phase()) {
                    popspa_sampler_phase = popspa_controller_.phase();
                    const uint64_t seed = static_cast<uint64_t>(params_.optimization.popspa_seed) +
                                          (*popspa_sampler_phase == POPSpaPhase::Recover ? 1 : 0);
                    train_dataloader->restart(
                        photograph_sampler(*train_dataset_, seed, popspa_controller_.phase_step(), drawn_views));
                }
                if (callback_busy_.load(std::memory_order_acquire)) {
                    try {
                        if (callback_queue_->ready()) {
                            callback_busy_.store(false, std::memory_order_release);
                        }
                    } catch (const std::exception& e) {
                        LOG_WARN("Callback queue query failed: {}", e.what());
                        callback_busy_.store(false, std::memory_order_release);
                    }
                }

                lfs::core::Camera* cam = nullptr;
                lfs::core::Tensor gt_image;
                train_phase = StepPhase::AcquireData;
                // Dataloader wait is outside train_step / steady_ms.
                const auto dl_wait_t0 = std::chrono::steady_clock::now();
                auto example_opt = train_dataloader->next();
                const auto dl_wait_t1 = std::chrono::steady_clock::now();
                const double view_wait_ms =
                    std::chrono::duration<double, std::milli>(dl_wait_t1 - dl_wait_t0).count();
                batch_wait_ms += view_wait_ms;
                if (!camera_groups && PerfBenchCollector::enabled())
                    PerfBenchCollector::instance().record_dataloader_wait(iter, view_wait_ms);
                if (!example_opt) {
                    const std::string detail = std::format(
                        "DataLoader ended unexpectedly at iteration {}",
                        current_iteration_.load());
                    LOG_ERROR("{}", detail);
                    append_terminal_error(lfs::make_error(lfs::ErrorInit{
                        .code = lfs::ErrorCode::Unavailable,
                        .domain = lfs::ErrorDomain::Training,
                        .user_message = "Training data loader ended unexpectedly.",
                        .detail = detail,
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    }));
                    break;
                }
                auto& example = *example_opt;
                camera_batch.size = example.camera_batch_size;
                cam = example.data.camera;
                LOG_TRACE("Training step {}: camera='{}' uid={}", iter, cam->image_name(), cam->uid());
                if (camera_groups && camera_batch.completed == 0) {
                    const auto frame = std::ranges::lower_bound(capture_times, cam->capture_seconds().value());
                    active_temporal_seconds_.store(*cam->capture_seconds(), std::memory_order_relaxed);
                    active_temporal_frame_.store({static_cast<int>(frame - capture_times.begin()) + 1, static_cast<int>(capture_times.size())}, std::memory_order_relaxed);
                }
                gt_image = std::move(example.data.image);

                for (const auto* fence : {&example.image_ready, &example.mask_ready}) {
                    if (*fence)
                        training_queue_->wait_for(**fence);
                }

                // Loss, edge weighting and MRNF accept the decoded image. Order
                // async upload/decode streams before re-homing onto the training queue.
                if (gt_image.is_valid()) {
                    gt_image.sync_to_stream(*training_queue_);
                }

                for (auto* fence : {&example.depth_ready, &example.normal_ready}) {
                    if (!*fence)
                        continue;
                    try {
                        training_queue_->wait_for(**fence);
                    } catch (...) {
                        orphaned_sidecar_events_.push_back(std::move(**fence));
                        throw;
                    }
                }
                // Store pipelined mask for use in train_step
                pipelined_mask_ = example.mask.has_value() ? std::move(*example.mask) : lfs::core::Tensor();
                pipelined_depth_ = example.depth.has_value() ? std::move(*example.depth) : lfs::core::Tensor();
                pipelined_normal_ = example.normal.has_value() ? std::move(*example.normal) : lfs::core::Tensor();
                pipelined_prior_target_width_ = example.prior_target_width;
                pipelined_prior_target_height_ = example.prior_target_height;
                pipelined_depth_own_size_ = example.depth_own_size;
                pipelined_normal_own_size_ = example.normal_own_size;
                pipelined_normal_failed_ = example.normal_failed;
                pipelined_prior_step_hint_ = example.prior_step_hint;
                if (pipelined_depth_.is_valid()) {
                    pipelined_depth_.set_stream(*training_queue_);
                }
                if (pipelined_normal_.is_valid()) {
                    pipelined_normal_.set_stream(*training_queue_);
                }
                if (gt_image.is_valid()) {
                    gt_image.set_stream(*training_queue_);
                }
                if (pipelined_mask_.is_valid()) {
                    pipelined_mask_.sync_to_stream(*training_queue_);
                    pipelined_mask_.set_stream(*training_queue_);
                }

                if (!logged_epoch2_loader_cache && epoch2_loader_sample_count > 0 &&
                    static_cast<size_t>(iter) >= epoch2_loader_sample_count) {
                    const auto stats = train_dataloader->get_stats();
                    LOG_DEBUG("[PipelinedImageLoader] after epoch 2: {} compressed entries, {:.1f} MiB RAM, "
                              "{} hits, {} misses",
                              stats.jpeg_cache_entries,
                              stats.jpeg_cache_bytes / (1024.0 * 1024.0),
                              stats.hot_path_hits,
                              stats.cold_path_misses);
                    logged_epoch2_loader_cache = true;
                }

                train_phase = StepPhase::Forward;
                const auto training_step_begin =
                    std::chrono::steady_clock::now();
                auto step_result = train_step(iter, cam, gt_image, camera_batch, stop_token);
                while (step_result && *step_result == StepDisposition::Retry)
                    step_result = train_step(iter, cam, gt_image, camera_batch, stop_token, /*replay_fast_capacity=*/true);
                batch_training_ms +=
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() -
                        training_step_begin)
                        .count();
                if (step_result && *step_result == StepDisposition::AccumulatedView) {
                    ++camera_batch.completed;
                    continue;
                }
                const double training_step_ms = std::exchange(batch_training_ms, 0.0);
                const double dl_wait_ms = std::exchange(batch_wait_ms, 0.0);
                if (camera_batch.committed) {
                    last_temporal_update = iter;
                    committed_temporal_views += camera_batch.size;
                    ++committed_temporal_steps;
                }
                camera_batch = {};
                if (camera_groups && PerfBenchCollector::enabled())
                    PerfBenchCollector::instance().record_dataloader_wait(iter, dl_wait_ms);

                bool repeat_iteration = false;
                if (!step_result) {
                    const auto recovery = classify_step_oom(step_result.error(), failed_step_);
                    // Forward already retries the same tile with its observation and group state intact.
                    // Replaying a temporal step here could double-count MRNF statistics from earlier views.
                    if (recovery == StepOomRecovery::Fail || camera_groups) {
                        terminal_error = std::move(step_result).error();
                        break;
                    }
                    if (auto recovered = recover_from_oom(step_result.error()); !recovered) {
                        terminal_error = std::move(recovered).error();
                        break;
                    }
                    // Memory another client holds for a moment frees by itself; back
                    // off instead of spinning on the same shortfall.
                    if (oom_steps_in_a_row > 0) {
                        const auto backoff = std::chrono::milliseconds(
                            std::min(kMaxStepOomBackoffMs, 50 << std::min(oom_steps_in_a_row - 1, 6u)));
                        const auto resume_at = std::chrono::steady_clock::now() + backoff;
                        while (std::chrono::steady_clock::now() < resume_at && !stop_token.stop_requested() &&
                               !stop_requested_.load())
                            std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    }
                    ++oom_steps_in_a_row;
                    repeat_iteration = recovery == StepOomRecovery::RetryIteration;
                    // Backward may have written gradients no update consumed.
                    active_gaussian_optimizer().zero_grad(iter);
                    if (ppisp_)
                        ppisp_->zero_grad();
                    if (bilateral_grid_)
                        bilateral_grid_->zero_grad();
                    if (repeat_iteration) {
                        LOG_WARN("Iteration {} ran out of VRAM ({} in a row); retrying it on another view", iter,
                                 oom_steps_in_a_row);
                    } else if (failed_step_.refine_undone) {
                        LOG_WARN("Refinement at iteration {} ran out of VRAM; dropped its new Gaussians and "
                                 "skipped the rest of the step",
                                 iter);
                    } else {
                        LOG_WARN("Iteration {} ran out of VRAM after its update; skipped the rest of it", iter);
                    }
                    step_result = repeat_iteration || (iter < get_total_iterations() && !stop_requested_.load() &&
                                                       !stop_token.stop_requested())
                                      ? StepDisposition::Continue
                                      : StepDisposition::Stop;
                } else {
                    if (first_training_step_.load(std::memory_order_relaxed) == FirstTrainingStep::NotRecorded) {
                        training_queue_->record(*first_training_step_fence_);
                        first_training_step_.store(FirstTrainingStep::Recorded, std::memory_order_release);
                    }
                    oom_steps_in_a_row = 0;
                    observe_training_step_duration(
                        iter, training_step_ms,
                        strategy_ &&
                            strategy_->is_refining(iter));
                    train_dataloader->observe_training_iteration(
                        training_step_ms, dl_wait_ms, iter);
                }

                // Transition to safe control phase and execute deferred Python callbacks
                lfs::training::CommandCenter::instance().set_phase(lfs::training::TrainingPhase::SafeControl);
                lfs::training::ControlBoundary::instance().drain_callbacks();

                if (*step_result == StepDisposition::Stop) {
                    break;
                }

                // Launch callback for async progress update (except first iteration)
                if (iter > 1 && callback_ && !callback_busy_.load(std::memory_order_acquire)) {
                    callback_busy_.store(true, std::memory_order_release);
                    try {
                        callback_queue_->enqueue_host_callback(
                            [](void* self) {
                                auto* trainer = static_cast<Trainer*>(self);
                                if (trainer->callback_) {
                                    trainer->callback_();
                                }
                                trainer->callback_busy_.store(false, std::memory_order_release);
                            },
                            this);
                    } catch (const std::exception& e) {
                        LOG_WARN("Failed to launch callback: {}", e.what());
                        callback_busy_.store(false, std::memory_order_release);
                    }
                }

                if (repeat_iteration)
                    continue;
                ++next_iter;
                if (static_cast<size_t>(next_iter) == params_.optimization.stop_refine)
                    lfs::diagnostics::VramProfiler::instance().mark("densification_stop");
            }

            if (camera_groups)
                LOG_INFO("Temporal optimizer committed {} steps from {} camera views",
                         committed_temporal_steps, committed_temporal_views);

            // Evaluate the actual compacted model after all POPSpa boundaries,
            // even if eval_steps lists only the regular training horizon. This also
            // covers resuming an already completed POPSpa model.
            const bool popspa_complete = popspa_enabled() && popspa_controller_.is_initialized() &&
                                         popspa_controller_.phase() == POPSpaPhase::Complete &&
                                         current_iteration_.load() >= get_total_iterations();
            // A resume at the terminal iteration starts at max+1, so there is no
            // training step in which to service an evaluation scheduled at max.
            const bool terminal_eval_due = !popspa_enabled() && next_iter > get_total_iterations() &&
                                           evaluator_->should_evaluate(current_iteration_.load(), get_total_iterations());
            if (!terminal_error && !stop_token.stop_requested() && !stop_requested_.load() &&
                evaluator_->is_enabled() && (popspa_complete || terminal_eval_due)) {
                evaluate_at(current_iteration_.load(), stop_token);
            }

            clearActiveImageLoader();
            active_image_loader_guard.release();

            if (const auto heatmap = getCameraLossHeatmap()) {
                publish_camera_loss_heatmap(*heatmap, current_iteration_.load(), /*wait=*/true);
                if (heatmap->outliers)
                    heatmap->outliers->log_outlier_summary();
            }

            const int ppisp_activation_step =
                lfs::core::param::SchedulePolicy(params_.optimization).ppisp_controller_start;
            const bool terminal_controller_phase =
                ppisp_controller_pool_ && params_.optimization.ppisp_use_controller &&
                !is_ppisp_frozen() && params_.optimization.ppisp_freeze_gaussians_on_distill &&
                current_iteration_.load() >= ppisp_activation_step;
            if (auto harvested = harvestLossReadbacks(true, terminal_controller_phase); !harvested) {
                auto typed = lfs::from_legacy_expected<void>(
                    std::move(harvested),
                    lfs::LegacyErrorContext{
                        .code = lfs::ErrorCode::Internal,
                        .domain = lfs::ErrorDomain::Training,
                        .operation = "loss readback finalization",
                        .source = LFS_SOURCE_SITE_CURRENT(),
                    });
                append_terminal_error(std::move(typed).error());
            } else if (const auto parameter = first_non_finite_parameter(strategy_->get_model())) {
                // Culled NaN primitives never reach the loss; refuse to finish on them.
                append_terminal_error(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::Internal,
                    .domain = lfs::ErrorDomain::Training,
                    .user_message = "Training finished with NaN/Inf model parameters",
                    .detail = std::format("Parameter '{}' holds NaN/Inf after iteration {}",
                                          *parameter, current_iteration_.load()),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }
        } catch (const lfs::Exception& e) {
            append_terminal_error(e.error());
        } catch (const std::exception& e) {
            const std::string_view detail = e.what();
            const bool image_read_error = detail.starts_with("Image probe failed:");
            const auto& localization = lfs::event::LocalizationManager::getInstance();
            append_terminal_error(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Internal,
                .domain = lfs::ErrorDomain::Training,
                .user_message = image_read_error
                                    ? (localization.hasKey("training.unreadable_image")
                                           ? LOC("training.unreadable_image")
                                           : "A training image could not be read. Open Details for the file and decoder error.")
                                    : "Training failed.",
                .detail = std::format("Training failed: {}", e.what()),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }

        if (deferred_evaluation_error_) {
            append_terminal_error(std::move(*deferred_evaluation_error_));
            deferred_evaluation_error_.reset();
        }

        train_phase = StepPhase::TerminalCleanup;
        // Install CommandCenter cleanup before any potentially throwing teardown step so
        // terminal cleanup can never leave CommandCenter thinking training is still active.
        auto& command_center = lfs::training::CommandCenter::instance();
        auto snapshot_guard = makeScopeGuard([&command_center, this]() {
            command_center.clear_snapshot(this);
        });

        if (callback_busy_.load()) {
            try {
                callback_queue_->wait();
            } catch (const std::exception& e) {
                append_terminal_error(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::Internal,
                    .domain = lfs::ErrorDomain::Training,
                    .user_message = "Failed to finish the training callback.",
                    .detail = std::format("Failed to finish training callback: {}",
                                          e.what()),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }
        }

        // A stop can arrive between views of the same optimizer step.
        if (temporal_range_)
            current_iteration_.store(last_temporal_update);
        const int terminal_iteration = popspa_completed_iteration_.load(std::memory_order_acquire) >= 0
                                           ? popspa_completed_iteration_.load(std::memory_order_acquire)
                                           : current_iteration_.load();
        current_iteration_.store(terminal_iteration);
        const bool user_stopped = stop_requested_.load() || stop_token.stop_requested();
        apply_pending_params_at_safe_point();
        pending_snapshot_finish_reason_ =
            terminal_error
                ? lfs::io::project::TrainingFinishReason::Error
            : user_stopped
                ? lfs::io::project::TrainingFinishReason::UserStopped
                : lfs::io::project::TrainingFinishReason::Completed;
        // A failed step leaves its hooks queued: they come before the terminal saves' hooks.
        lfs::training::CommandCenter::instance().set_phase(lfs::training::TrainingPhase::SafeControl);
        lfs::training::ControlBoundary::instance().drain_callbacks();
        if (!terminal_error && strategy_ && !gpu_device_lost())
            publish_settled_model();
        // A save-project-at-iter capture that needed replan is re-queued for
        // the next post-step. When the target is the final iteration there is
        // no next post-step; drain here (layout is stable) before the terminal save.
        {
            bool drain_requested_project_snapshot = false;
            {
                std::lock_guard lock(project_snapshot_mutex_);
                drain_requested_project_snapshot = requested_project_path_.has_value();
            }
            if (drain_requested_project_snapshot && !gpu_device_lost()) {
                wait_for_project_writer();
                consume_requested_project_snapshot(terminal_iteration);
                finish_project_writer();
            }
        }

        if (!terminal_error && params_.save_project_at_iteration.size() == 1 &&
            !params_.save_project_path.empty()) {
            // The requested save may still be writing; its outcome is only
            // known once it ends, and the terminal save would clear it.
            wait_for_project_writer();
            std::optional<lfs::Error> save_error;
            std::string save_error_message;
            {
                std::lock_guard lock(project_snapshot_mutex_);
                save_error = last_project_writer_typed_error_;
                save_error_message = last_project_writer_error_;
            }
            if (!save_error_message.empty()) {
                if (save_error) {
                    append_terminal_error(std::move(*save_error));
                } else {
                    append_terminal_error(lfs::make_error(lfs::ErrorInit{
                        .code = lfs::ErrorCode::Internal,
                        .domain = lfs::ErrorDomain::IO,
                        .user_message = "Requested iteration project save failed.",
                        .detail = std::format("Failed to save requested project '{}': {}",
                                              lfs::core::path_to_utf8(params_.save_project_path),
                                              save_error_message),
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    }));
                }
            }
        }
        TrainerProjectSavePolicy terminal_save_policy;
        std::optional<std::filesystem::path> terminal_project_path;
        {
            std::lock_guard lock(project_snapshot_mutex_);
            terminal_save_policy = trainer_project_save_policy_;
            if (live_project_path_ &&
                !live_project_path_->empty()) {
                terminal_project_path = *live_project_path_;
            }
        }
        // Before the terminal save, whose own failure must not drop the final
        // standalone --save-project-at-iter file.
        // Only a completed run is cropped: a stopped one saves every splat so it can resume, and its exports
        // are cropped instead (export_cropbox()).
        if (!terminal_error && !user_stopped && params_.optimization.crop_to_cropbox) {
            if (auto cropped = crop_to_training_cropbox(); !cropped)
                append_terminal_error(std::move(cropped).error());
        }
        if (!terminal_error && !user_stopped && skybox_active()) {
            if (auto fitted = fit_model_inside_skybox(terminal_iteration); !fitted)
                append_terminal_error(std::move(fitted).error());
        }

        // The CPU terminal transition must survive GPU teardown failures.
        const auto release_training_memory = [&] {
            try {
                if (gpu_device_lost()) {
                    if (const auto* const lens = training_op_extensions(core::default_gpu_backend()).lens)
                        lens->release_caches();
                    return;
                }
                release_training_transient_state_at_boundary();
                if (training_ops_ != nullptr && training_ops_->fast != nullptr)
                    training_ops_->fast->release_caches(fast_saved_);
                training_session_ops().resize_arena("B3 training end", true);
                if (training_ops_ != nullptr && training_ops_->gsplat != nullptr)
                    training_ops_->gsplat->release_caches(gsplat_saved_);
                lfs::core::Tensor::trim_memory_pool();
            } catch (const std::exception& e) {
                append_terminal_error(lfs::make_error(lfs::ErrorInit{
                    .code = gpu_device_lost() ? lfs::ErrorCode::DeviceLost : lfs::ErrorCode::Internal,
                    .domain = lfs::ErrorDomain::Training,
                    .user_message = "Training GPU cleanup failed.",
                    .detail = e.what(),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }
        };
        // No training or evaluation work follows this boundary. Release the
        // raster/loss workspaces and decoded-image cache before staging the
        // terminal checkpoint so they do not overlap the save payload.
        clearActiveImageLoader();
        cache_loader.clear_cpu_cache();
        release_training_memory();

        const bool training_failed = terminal_error.has_value();
        if (training_failed)
            pending_snapshot_finish_reason_ = lfs::io::project::TrainingFinishReason::Error;
        const bool authorize_terminal_save =
            (user_stopped || terminal_error)
                ? terminal_save_policy.on_stop_or_error
                : terminal_save_policy.on_completion;
        if (authorize_terminal_save && !gpu_device_lost() &&
            terminal_project_path) {
            saving_model_.store(true, std::memory_order_release);
            if (terminal_error) {
                // The save can take long or fail on its own: report why training stopped first.
                LOG_ERROR("Training stopped at iteration {}: {}", terminal_iteration,
                          lfs::format_for_developer(*terminal_error));
            }
            try {
                LOG_INFO("Saving {} project at iteration {}...",
                         terminal_error ? "emergency" : (user_stopped ? "stopped" : "final"),
                         terminal_iteration);
                if (auto save_result = save_project_to(
                        *terminal_project_path,
                        terminal_iteration);
                    !save_result) {
                    if (terminal_error) {
                        LOG_ERROR("Emergency project save failed at iteration {} to '{}': {} "
                                  "(original training error preserved)",
                                  terminal_iteration,
                                  lfs::core::path_to_utf8(*terminal_project_path),
                                  save_result.error());
                    } else {
                        std::optional<lfs::Error> typed_save_error;
                        {
                            std::lock_guard lock(project_snapshot_mutex_);
                            typed_save_error = last_project_writer_typed_error_;
                        }
                        if (typed_save_error) {
                            append_terminal_error(std::move(*typed_save_error));
                        } else {
                            append_terminal_error(lfs::make_error(lfs::ErrorInit{
                                .code = lfs::ErrorCode::Internal,
                                .domain = lfs::ErrorDomain::Training,
                                .user_message = "Terminal training save failed.",
                                .detail = std::format("Terminal save failed at iteration {}: {}",
                                                      terminal_iteration, save_result.error()),
                                .detection = LFS_SOURCE_SITE_CURRENT(),
                            }));
                        }
                        terminal_error = std::move(*terminal_error).with_context(kTerminalSaveOperation, LFS_SOURCE_SITE_CURRENT());
                        // A headless process exits after a failed save and would take the trained model with it.
                        auto fallback = getParams();
                        if (fallback.optimization.headless) {
                            fallback.export_formats = {lfs::core::param::OutputFormat::PLY};
                            if (export_final_splats(*this, fallback))
                                LOG_ERROR("The project was not saved at iteration {}; the trained splats were exported "
                                          "as PLY to {}",
                                          terminal_iteration,
                                          lfs::core::path_to_utf8(fallback.dataset.output_path));
                        }
                    }
                } else {
                    if (terminal_error) {
                        LOG_INFO("Emergency project save succeeded at iteration {} to '{}'",
                                 terminal_iteration,
                                 lfs::core::path_to_utf8(*save_result));
                    }
                    const auto params = getParams();
                    if (!params.optimization.headless) {
                        // Failures are logged per format; the GUI run already finished.
                        auto exported = export_final_splats(*this, params);
                        if (!exported && params.temporal_training)
                            append_terminal_error(std::move(exported.error()));
                    }
                }
            } catch (const std::exception& e) {
                if (terminal_error) {
                    LOG_ERROR("Emergency project save threw at iteration {} to '{}': {} "
                              "(original training error preserved)",
                              terminal_iteration,
                              lfs::core::path_to_utf8(*terminal_project_path),
                              e.what());
                } else {
                    auto failure = project_snapshot_error(lfs::ErrorCode::Internal,
                                                          std::format("Terminal save threw at iteration {}: {}", terminal_iteration, e.what()), LFS_SOURCE_SITE_CURRENT());
                    append_terminal_error(std::move(failure).with_context(kTerminalSaveOperation, LFS_SOURCE_SITE_CURRENT()));
                }
            }
            pending_snapshot_finish_reason_ =
                lfs::io::project::TrainingFinishReason::None;
            saving_model_.store(false, std::memory_order_release);
        } else {
            const char* skip_reason =
                gpu_device_lost() ? "GPU device lost"
                : authorize_terminal_save
                    ? "no project path is bound"
                : user_stopped
                    ? "saves on user stop are not authorized"
                : terminal_error
                    ? "saves on training error are not authorized"
                    : "not authorized";
            LOG_INFO(
                "Training ended at iteration {} without a project save: {}",
                terminal_iteration,
                skip_reason);
        }
        // A standalone --save-project-at-iter file at the final iteration follows
        // the crop above. Failed ones fail the run only here, so the terminal
        // save and every other requested iteration still ran.
        if (saves_standalone_projects()) {
            if (terminal_save_policy.at_step_boundaries && terminal_iteration == get_total_iterations() &&
                std::ranges::contains(params_.save_project_at_iteration, static_cast<size_t>(terminal_iteration))) {
                if (training_failed)
                    LOG_WARN("Not saving iteration {} for --save-project-at-iter: training failed", terminal_iteration);
                else
                    save_standalone_project(terminal_iteration);
            }
            wait_for_project_writer();
            std::optional<lfs::Error> standalone_error;
            {
                std::lock_guard lock(project_snapshot_mutex_);
                standalone_error = std::exchange(project_at_iteration_error_, std::nullopt);
            }
            if (standalone_error)
                append_terminal_error(std::move(*standalone_error));
        }

        // A dead train loop must not report an active pause: stale is_paused_
        // makes finished-trainer saves skip the synchronous flush and wait
        // forever on a safe point.
        pause_requested_ = false;
        is_paused_ = false;
        {
            std::lock_guard<std::mutex> lock(params_mutex_);
            is_running_ = false;
        }
        lfs::core::image_io::wait_for_pending_saves();

        try {
            if (progress_) {
                progress_->complete(user_stopped, terminal_iteration);
            }
            if (evaluator_) {
                evaluator_->save_report();
            }
            if (pose_refinement_) {
                {
                    std::unique_lock render_lock(render_mutex_);
                    pose_refinement_->commit();
                }
                const auto& output = params_.dataset.output_path;
                if (auto written = pose_refinement_->write_table(output / "pose_refinement.tsv"); !written)
                    LOG_ERROR("Pose refinement table: {}", lfs::format_for_developer(written.error()));
                if (scene_) {
                    if (auto written = write_scene_cameras_colmap(*scene_, params_.dataset.data_path,
                                                                  output / "cameras_refined",
                                                                  params_.dataset.colmap_from_scene);
                        !written)
                        LOG_WARN("Refined cameras not written as COLMAP files: {}",
                                 lfs::format_for_developer(written.error()));
                }
            }
            if (auto written = write_capture_sessions_report(); !written)
                LOG_WARN("Capture sessions not written: {}", lfs::format_for_developer(written.error()));
            if (progress_ && strategy_) {
                progress_->print_final_summary(static_cast<int>(strategy_->get_model().size()),
                                               terminal_iteration, user_stopped);
            }
            if (PerfBenchCollector::enabled()) {
                const auto report_path =
                    params_.dataset.output_path / "perf_bench.json";
                PerfBenchCollector::instance().finalize(report_path);
            }
        } catch (const std::exception& e) {
            append_terminal_error(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Internal,
                .domain = lfs::ErrorDomain::Training,
                .user_message = "Terminal training reporting failed.",
                .detail = std::format("Terminal reporting failed: {}", e.what()),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }

        // Again for what the terminal save, the exports and the report took.
        release_training_memory();
        try {
            lfs::training::HookContext ctx{
                .iteration = terminal_iteration,
                .loss = current_loss_.load(),
                .num_gaussians = strategy_ ? reported_gaussian_count(strategy_->get_model()) : 0,
                .is_refining = strategy_ ? strategy_->is_refining(terminal_iteration) : false,
                .trainer = this,
                .terminal_outcome = terminal_error ? lfs::training::TrainingOutcome::Failed
                                    : user_stopped ? lfs::training::TrainingOutcome::Stopped
                                                   : lfs::training::TrainingOutcome::Completed};
            command_center.set_phase(lfs::training::TrainingPhase::SafeControl);
            command_center.update_snapshot(
                ctx, get_total_iterations(), is_paused_.load(), false, user_stopped,
                lfs::training::TrainingPhase::SafeControl);
            auto& boundary = lfs::training::ControlBoundary::instance();
            boundary.notify(lfs::training::ControlHook::TrainingEnd, ctx);
            boundary.drain_callbacks();
        } catch (const std::exception& e) {
            append_terminal_error(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::Internal,
                .domain = lfs::ErrorDomain::Training,
                .user_message = "Training-end callback dispatch failed.",
                .detail = std::format("TrainingEnd callback dispatch failed: {}", e.what()),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }

        if (terminal_error) {
            return lfs::Status::failure(
                attach_train_stamp(std::move(*terminal_error)));
        }
        if (skybox_ && skybox_->step_count() > 0 && skybox_active()) {
            const auto existing_snap = skybox_snapshot();
            std::optional<lfs::core::SkyboxShellBounds> preserved_bounds;
            if (existing_snap && existing_snap->shell_radius > 0.0f) {
                preserved_bounds = lfs::core::SkyboxShellBounds{
                    .center = existing_snap->shell_center,
                    .radius = existing_snap->shell_radius,
                };
            }
            publish_skybox_snapshot(preserved_bounds);
            if (const auto snap = skybox_snapshot()) {
                glm::vec3 up(snap->up_axis[0], snap->up_axis[1], snap->up_axis[2]);
                const float up_len = glm::length(up);
                up = (std::isfinite(up_len) && up_len > 1e-4f) ? (up / up_len) : glm::vec3(0.0f, -1.0f, 0.0f);
                const glm::vec3 ref = std::abs(up.y) < 0.9f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
                const glm::vec3 e1 = glm::normalize(glm::cross(ref, up));
                const glm::vec3 e2 = glm::cross(up, e1);
                const auto zenith = lfs::core::eval_skybox_sh_rgb(*snap, up.x, up.y, up.z);
                const auto nadir = lfs::core::eval_skybox_sh_rgb(*snap, -up.x, -up.y, -up.z);
                std::array<float, 3> horizon{};
                for (const glm::vec3& d : {e1, -e1, e2, -e2}) {
                    const auto r = lfs::core::eval_skybox_sh_rgb(*snap, d.x, d.y, d.z);
                    for (int c = 0; c < 3; ++c)
                        horizon[c] += 0.25f * r[c];
                }
                LOG_INFO("Skybox SH{} ({} steps) RGB: zenith=({:.3f},{:.3f},{:.3f}) horizon=({:.3f},{:.3f},{:.3f}) nadir=({:.3f},{:.3f},{:.3f})",
                         snap->degree, skybox_->step_count(),
                         zenith[0], zenith[1], zenith[2],
                         horizon[0], horizon[1], horizon[2],
                         nadir[0], nadir[1], nadir[2]);
            }
        }
        LOG_INFO("Training {}", user_stopped ? "stopped by user" : "completed successfully");
        return {};
    }

    void Trainer::set_trainer_project_save_policy(
        TrainerProjectSavePolicy policy) {
        std::lock_guard lock(project_snapshot_mutex_);
        trainer_project_save_policy_ = policy;
    }

    void Trainer::set_project_snapshot_payload_bindings(
        lfs::io::project::ScenePayloadBindings bindings) {
        std::lock_guard lock(project_snapshot_mutex_);
        project_snapshot_payload_bindings_ =
            std::move(bindings);
    }

    Trainer::TrainerProjectSavePolicy
    Trainer::trainer_project_save_policy() const {
        std::lock_guard lock(project_snapshot_mutex_);
        return trainer_project_save_policy_;
    }

    std::optional<std::filesystem::path>
    Trainer::bound_project_path() const {
        std::lock_guard lock(project_snapshot_mutex_);
        if (live_project_path_ &&
            !live_project_path_->empty()) {
            return *live_project_path_;
        }
        return std::nullopt;
    }

    void Trainer::set_live_project_snapshot(
        std::optional<std::filesystem::path> path,
        std::function<std::optional<
            ProjectSnapshotDocumentContext>()>
            context_provider,
        std::optional<std::filesystem::path> headless_source_path) {
        std::lock_guard lock(project_snapshot_mutex_);
        if (live_project_path_ != path || headless_project_source_path_ != headless_source_path)
            retained_project_source_.reset();
        if (!context_provider && !retained_project_source_) {
            const auto source = headless_source_path ? headless_source_path : path;
            if (source && lfs::core::native_fs::exists(*source)) {
                auto reader = lfs::io::project::ProjectReader::open(*source);
                if (reader)
                    retained_project_source_ = std::make_shared<lfs::io::project::ProjectReader>(std::move(*reader));
            }
        }
        live_project_path_ = std::move(path);
        headless_project_source_path_ = std::move(headless_source_path);
        live_document_context_provider_ =
            std::move(context_provider);
    }

    void Trainer::attach_live_document_context(
        std::optional<ProjectSnapshotDocumentContext>&
            document_context) const {
        if (document_context) {
            return;
        }
        std::function<std::optional<
            ProjectSnapshotDocumentContext>()>
            provider;
        {
            std::lock_guard lock(
                project_snapshot_mutex_);
            provider = live_document_context_provider_;
        }
        if (!provider) {
            return;
        }
        document_context = provider();
    }

    int Trainer::project_snapshot_iteration() const {
        if (const int completed = popspa_completed_iteration_.load(std::memory_order_acquire); completed >= 0)
            return completed;
        const int current = current_iteration_.load();
        if (is_paused_.load() && !evaluation_active_.load() && current > 0) {
            return current - 1;
        }
        return current;
    }

    std::expected<std::filesystem::path, std::string>
    Trainer::save_project_to(
        const std::filesystem::path& requested_path,
        const int iteration,
        std::optional<ProjectSnapshotDocumentContext>
            document_context) {
        if (!strategy_ || !scene_) {
            return std::unexpected(
                "Cannot save project: no initialized training scene");
        }
        if (iteration < 0) {
            return std::unexpected(
                "Cannot save project: iteration is negative");
        }

        attach_live_document_context(document_context);
        std::filesystem::path path = requested_path;
        if (path.empty()) {
            auto bound = bound_project_path();
            if (!bound) {
                return std::unexpected(
                    "No project destination is bound for this trainer");
            }
            path = std::move(*bound);
        }
        if (path.extension() != ".licht") {
            return std::unexpected(
                "Project destination must end in .licht");
        }

        finish_project_writer();
        auto chapters =
            reserve_project_snapshot_chapters();
        if (!chapters) {
            const auto message = lfs::format_for_developer(chapters.error());
            std::lock_guard lock(project_snapshot_mutex_);
            fail_project_request_locked(0, message, chapters.error());
            return std::unexpected(message);
        }
        if (document_context &&
            pending_snapshot_finish_reason_ !=
                lfs::io::project::
                    TrainingFinishReason::None) {
            document_context->metrics.finish_reason =
                pending_snapshot_finish_reason_;
        }
        {
            std::lock_guard lock(
                project_snapshot_mutex_);
            (*chapters)->document_context =
                std::move(document_context);
            prestaged_project_chapters_ =
                std::move(*chapters);
            prestaged_project_request_id_ = 0;
            last_project_writer_error_.clear();
            last_project_writer_typed_error_.reset();
        }

        prepare_project_snapshot_at_safe_point(
            iteration, path);
        capture_project_snapshot_at_safe_point(
            iteration);
        finish_project_writer();
        run_save_hooks();

        std::lock_guard lock(project_snapshot_mutex_);
        if (!last_project_writer_error_.empty()) {
            return std::unexpected(
                last_project_writer_error_);
        }
        if (last_project_snapshot_path_ != path) {
            return std::unexpected(
                "Project snapshot did not publish the requested destination");
        }
        return path;
    }

    void Trainer::record_project_at_iteration_failure_locked(const int iteration,
                                                             const std::filesystem::path& path,
                                                             const std::string_view reason,
                                                             const lfs::ErrorCode code) {
        auto detail = std::format("Failed to save iteration {} to '{}': {}", iteration,
                                  lfs::core::path_to_utf8(path), reason);
        LOG_ERROR("{}", detail);
        auto error = lfs::make_error(lfs::ErrorInit{
            .code = code,
            .domain = lfs::ErrorDomain::IO,
            .user_message = "Requested iteration project save failed.",
            .detail = std::move(detail),
            .detection = LFS_SOURCE_SITE_CURRENT(),
        });
        if (project_at_iteration_error_)
            project_at_iteration_error_ = std::move(*project_at_iteration_error_).with_suppressed(std::move(error));
        else
            project_at_iteration_error_ = std::move(error);
    }

    std::filesystem::path Trainer::standalone_project_path(const int iteration) const {
        auto path = params_.save_project_path.parent_path() / params_.save_project_path.stem();
        path += std::format("_{}.licht", iteration);
        return path;
    }

    void Trainer::save_standalone_project(const int iteration) {
        const auto path = standalone_project_path(iteration);
        const auto fail = [&](const std::string_view reason, const lfs::ErrorCode code = lfs::ErrorCode::Internal) {
            std::lock_guard lock(project_snapshot_mutex_);
            record_project_at_iteration_failure_locked(iteration, path, reason, code);
        };
        if (lfs::core::native_fs::exists(path)) {
            fail("it already exists", lfs::ErrorCode::AlreadyExists);
            return;
        }
        auto chapters = reserve_project_snapshot_chapters();
        if (!chapters) {
            fail(lfs::format_for_developer(chapters.error()));
            return;
        }
        const auto standalone = *chapters;
        standalone->standalone = true;
        standalone->iteration = iteration;

        // Let the running writer and any pending request finish, so this capture
        // happens at this iteration. The CLI slot keeps it apart from coalesced
        // explicit requests: it neither replaces a pending one nor is replaced.
        wait_for_project_writer();
        consume_requested_project_snapshot(iteration);
        wait_for_project_writer();
        {
            std::lock_guard lock(project_snapshot_mutex_);
            popspa_cli_project_chapters_ = standalone;
        }
        prepare_project_snapshot_at_safe_point(iteration, path);
        capture_project_snapshot_at_safe_point(iteration);

        // A started writer records its own failure. Otherwise the capture failed.
        std::lock_guard lock(project_snapshot_mutex_);
        if (popspa_cli_project_chapters_ == standalone)
            popspa_cli_project_chapters_.reset();
        else if (project_writer_thread_.joinable())
            return;
        record_project_at_iteration_failure_locked(
            iteration, path,
            last_project_writer_error_.empty() ? "the snapshot was not captured" : last_project_writer_error_);
    }

    void Trainer::reset_evaluation_appearance() {
        if (!evaluator_)
            return;
        if (!params_.optimization.ppisp_active() || !ppisp_ || !ppisp_->isFinalized()) {
            evaluator_->set_appearance({});
            return;
        }
        evaluator_->set_appearance([this, cache = std::make_shared<HoldoutAppearanceCache>()](
                                       const core::Tensor& rgb, const core::Camera& cam) {
            return applyPPISPForEval(rgb, cam, cache.get());
        });
    }

    void Trainer::log_eval_appearance() const {
        if (!evaluator_->has_appearance())
            return;
        const int n = eval_ppisp_applied_.load();
        const int nearest = eval_ppisp_nearest_.load();
        const int exif = eval_ppisp_exif_.load();
        LOG_INFO("Eval: PPISP applied to {} frames ({} from the nearest training frames, {} with EXIF exposure)",
                 n, nearest, exif);
    }

    lfs::core::Tensor Trainer::applyPPISPForEval(const lfs::core::Tensor& rgb,
                                                 const lfs::core::Camera& cam, HoldoutAppearanceCache* cache) const {
        eval_ppisp_applied_.fetch_add(1, std::memory_order_relaxed);

        const auto params = getParams();
        if (!ppisp_ || !params.optimization.ppisp_active() || !ppisp_->isFinalized() ||
            rgb.shape().rank() != 3) {
            return rgb;
        }

        auto rgb_chw = rgb.device() == lfs::core::Device::GPU ? rgb : rgb.gpu();
        if (rgb_chw.shape()[0] != 3 && rgb_chw.shape()[2] == 3) {
            rgb_chw = rgb_chw.permute({2, 0, 1}).contiguous();
        } else if (!rgb_chw.is_contiguous()) {
            rgb_chw = rgb_chw.contiguous();
        }

        auto* const pool = controller_pool_for_save(get_current_iteration());
        const int eval_ppisp_uid = ppisp_frame_uid(cam);
        if (pool && params.optimization.ppisp_use_controller) {
            const int camera_idx = ppisp_camera_index(eval_ppisp_uid, cam.camera_id());
            const int controller_idx =
                (camera_idx >= 0 && camera_idx < pool->num_cameras()) ? camera_idx : 0;
            std::lock_guard<std::mutex> controller_lock(pool->predict_mutex());
            const auto controller_params = pool->predict(controller_idx, rgb_chw.unsqueeze(0), 1.0f);
            return ppisp_->apply_with_controller_params(rgb_chw, controller_params, controller_idx);
        }

        int camera_id = cam.camera_id();
        if (!ppisp_->is_known_camera(camera_id)) {
            camera_id = ppisp_->majority_camera_id();
        }

        if (ppisp_->is_known_frame(eval_ppisp_uid)) {
            return ppisp_->apply(rgb_chw, camera_id, eval_ppisp_uid);
        }

        if (params.optimization.ppisp_holdout_appearance == core::param::PPISPHoldoutAppearance::Nearest &&
            train_dataset_) {
            std::optional<HoldoutAppearanceCache> temporary;
            if (!cache)
                cache = &temporary.emplace();
            const auto [selection, delta] = cache->select(*this, cam, params.optimization.ppisp_exposure_from_exif);
            if (selection) {
                eval_ppisp_nearest_.fetch_add(1, std::memory_order_relaxed);
                return ppisp_->apply_interpolated_frames(rgb_chw, selection->camera_id, selection->left_uid,
                                                         selection->right_uid, selection->fraction, delta);
            }
        }

        float exposure = 0.0f;
        if (ppisp_exif_exposure_mean_) {
            const auto ev = lfs::core::exif_exposure_ev_for_training_image(
                cam.image_path(), params.dataset.data_path);
            if (ev) {
                exposure = std::clamp(0.5f * (static_cast<float>(*ev) - *ppisp_exif_exposure_mean_),
                                      -16.0f, 16.0f);
                eval_ppisp_exif_.fetch_add(1, std::memory_order_relaxed);
            }
        }

        return ppisp_->apply_with_exposure(rgb_chw, camera_id, exposure);
    }

    bool Trainer::has_multiview_undistort_views() const {
        return train_dataset_ && std::ranges::any_of(train_dataset_->get_cameras(), [](const auto& cam) {
                   return cam && cam->is_undistort_prepared() && lfs::core::is_view(cam->undistort_params());
               });
    }

    int Trainer::ppisp_frame_uid(const lfs::core::Camera& cam) const {
        if (ppisp_ && ppisp_->is_known_frame(cam.uid())) {
            return cam.uid();
        }
        return cam.photograph_uid();
    }

    int Trainer::ppisp_camera_index(const int camera_uid, const int camera_id) const {
        if (ppisp_->is_known_frame(camera_uid)) {
            return ppisp_->camera_index(ppisp_->camera_for_frame(camera_uid));
        }
        // A held-out view of a training camera takes that camera's ISP and controller.
        return ppisp_->is_known_camera(camera_id) ? ppisp_->camera_index(camera_id) : 0;
    }

    lfs::core::Tensor Trainer::applyPPISPForViewport(const lfs::core::Tensor& rgb, const int camera_uid,
                                                     const PPISPViewportOverrides& overrides,
                                                     const bool use_controller,
                                                     const PPISPRegion& region) const {
        const auto params = getParams();
        if (!ppisp_ || !params.optimization.ppisp_active() || rgb.shape().rank() != 3) {
            return rgb;
        }

        const bool is_chw = (rgb.shape()[0] == 3);
        const auto rgb_chw = is_chw ? rgb : rgb.permute({2, 0, 1}).contiguous();
        int frame_uid = camera_uid;
        bool is_training_camera = ppisp_->is_known_frame(frame_uid);
        int camera_id = -1;
        if (!is_training_camera && scene_) {
            if (const auto camera = std::as_const(*scene_).getCameraByUid(camera_uid)) {
                camera_id = camera->camera_id();
                if (ppisp_->is_known_frame(camera->photograph_uid())) {
                    frame_uid = camera->photograph_uid();
                    is_training_camera = true;
                }
            }
        }
        const bool has_controller = ppisp_controller_pool_ && params.optimization.ppisp_use_controller;
        const int camera_idx = ppisp_camera_index(frame_uid, camera_id);

        lfs::core::Tensor result;

        if (use_controller && has_controller) {
            const int controller_idx =
                (camera_idx >= 0 && camera_idx < ppisp_controller_pool_->num_cameras()) ? camera_idx : 0;
            std::lock_guard<std::mutex> controller_lock(ppisp_controller_pool_->predict_mutex());
            const auto controller_params = ppisp_controller_pool_->predict(controller_idx, rgb_chw.unsqueeze(0), 1.0f);
            result = overrides.isIdentity()
                         ? ppisp_->apply_with_controller_params(rgb_chw, controller_params, controller_idx, region)
                         : ppisp_->apply_with_controller_params_and_overrides(rgb_chw, controller_params, controller_idx,
                                                                              toRenderOverrides(overrides), region);
        } else if (is_training_camera) {
            const int resolved_camera_id = ppisp_->camera_for_frame(frame_uid);
            result = overrides.isIdentity() ? ppisp_->apply(rgb_chw, resolved_camera_id, frame_uid, region)
                                            : ppisp_->apply_with_overrides(rgb_chw, resolved_camera_id, frame_uid,
                                                                           toRenderOverrides(overrides), region);
        } else {
            // Manual viewport overrides should remain usable on novel views even without a controller.
            // Fall back to any learned PPISP frame/camera pair so the user can still inspect exposure,
            // vignette, white-balance, and CRF adjustments on free-orbit renders.
            const int fallback_camera = ppisp_->any_camera_id();
            const int fallback_frame = ppisp_->any_frame_uid();
            result = overrides.isIdentity()
                         ? ppisp_->apply(rgb_chw, fallback_camera, fallback_frame, region)
                         : ppisp_->apply_with_overrides(rgb_chw, fallback_camera, fallback_frame,
                                                        toRenderOverrides(overrides), region);
        }

        return is_chw ? result : result.permute({1, 2, 0}).contiguous();
    }

    PPISPControllerPool* Trainer::controller_pool_for_save(const int iteration) const {
        if (!ppisp_controller_pool_) {
            return nullptr;
        }
        if (is_ppisp_frozen()) {
            return ppisp_controller_pool_.get();
        }
        const auto params = getParams();
        return iteration >= lfs::core::param::SchedulePolicy(params.optimization).ppisp_controller_start
                   ? ppisp_controller_pool_.get()
                   : nullptr;
    }

    lfs::core::param::TrainingParameters Trainer::params_for_project_snapshot() const {
        auto params = [this] {
            std::lock_guard lock(params_mutex_);
            auto snapshot = params_;
            snapshot.depth_anchor_seed_v1 = depth_anchor_seed_;
            return snapshot;
        }();
        if (scene_) {
            const auto disabled = scene_->getTrainingDisabledCameraUids();
            params.disabled_camera_uids.assign(disabled.begin(), disabled.end());
        }
        absolutize_dataset_path_for_snapshot(params.dataset.data_path);
        return params;
    }

    std::expected<int, std::string> Trainer::load_checkpoint(
        const std::filesystem::path& checkpoint_path) {
        std::error_code error;
        const auto source_bytes =
            lfs::core::native_fs::file_size(
                checkpoint_path, error);
        if (error) {
            return std::unexpected(
                std::format(
                    "Cannot stat checkpoint '{}': {}",
                    lfs::core::path_to_utf8(
                        checkpoint_path),
                    error.message()));
        }
        std::ifstream source(
            lfs::core::native_fs::native_path(checkpoint_path),
            std::ios::binary);
        if (!source) {
            return std::unexpected(
                std::format(
                    "Cannot open checkpoint '{}'",
                    lfs::core::path_to_utf8(
                        checkpoint_path)));
        }
        return load_checkpoint(
            source, source_bytes,
            lfs::core::path_to_utf8(
                checkpoint_path));
    }

    CheckpointLoadResult Trainer::load_checkpoint(
        std::istream& source,
        const std::uint64_t source_bytes,
        const std::string_view source_name,
        lfs::core::SplatData* preloaded_model) {
        if (!strategy_) {
            return std::unexpected("Cannot load checkpoint: no strategy initialized");
        }
        const lfs::core::TensorWorkQueue::Scope load_scope(*training_queue_);
        last_elongation_clamp_.reset();
        if (source_bytes == 0 ||
            source_bytes >
                lfs::core::
                    MAX_CHECKPOINT_FILE_BYTES) {
            return std::unexpected(
                "Embedded checkpoint size is invalid");
        }

        source.clear();
        source.seekg(0, std::ios::beg);
        if (!source)
            return std::unexpected(std::format("Cannot seek {} to byte zero", source_name));
        const auto saved_header = core::load_checkpoint_header(source, source_bytes);
        if (!saved_header)
            return std::unexpected(saved_header.error());
        const bool temporal_checkpoint = core::has_flag(saved_header->flags, core::CheckpointFlags::HAS_TEMPORAL_MOTION);
        if (auto error = validate_checkpoint_training_mode(*saved_header, *strategy_, params_.temporal_training); !error.empty())
            return std::unexpected(std::move(error));
        std::optional<core::TemporalSplatTimeRange> checkpoint_range;
        if (temporal_checkpoint) {
            auto range = compute_temporal_range();
            if (!range)
                return std::unexpected(lfs::format_for_developer(range.error()));
            checkpoint_range = *range;
        }

        // Create bilateral grid before loading if needed (checkpoint may contain grid state)
        if (params_.optimization.bilateral_grid_active() && !bilateral_grid_) {
            if (auto init_result = initialize_bilateral_grid(); !init_result) {
                LOG_WARN("Failed to init bilateral grid for resume: {}", init_result.error());
            }
        }

        // Create PPISP before loading if needed
        if (params_.optimization.ppisp_active() && !ppisp_) {
            if (auto init_result = initialize_ppisp(); !init_result) {
                LOG_WARN("Failed to init PPISP for resume: {}", init_result.error());
            }
        }

        // Create PPISP controller pool before loading if needed
        if (params_.optimization.ppisp_use_controller && !ppisp_controller_pool_) {
            bool should_initialize_controller = true;
            if (is_ppisp_frozen()) {
                should_initialize_controller =
                    core::has_flag(saved_header->flags, core::CheckpointFlags::HAS_PPISP_CONTROLLER);
                if (!should_initialize_controller)
                    LOG_INFO("Checkpoint has no PPISP controller pool; frozen controller state remains disabled");
            }
            if (should_initialize_controller) {
                if (auto init_result = initialize_ppisp_controller(); !init_result) {
                    LOG_WARN("Failed to init PPISP controller pool for resume: {}", init_result.error());
                }
            }
        }

        if (!calibration_correction_ && (params_.optimization.calibration_correction ||
                                         checkpoint_has_calibration_correction(source, source_bytes, *saved_header))) {
            if (auto init = initialize_calibration_correction(); !init)
                return std::unexpected(std::string(init.error().user_message()));
        }
        const bool restore_popspa = popspa_enabled() ||
                                    core::has_flag(saved_header->flags, core::CheckpointFlags::HAS_POPSPA);
        const bool has_skybox_block = checkpoint_has_skybox(source, source_bytes, *saved_header);
        bool saved_enclosed = false;
        if (!has_skybox_block) {
            source.clear();
            source.seekg(0, std::ios::beg);
            const auto saved = core::load_checkpoint_params(source, source_bytes);
            saved_enclosed = saved && saved->optimization.use_lidar_priors &&
                             saved->optimization.bg_mode == lfs::core::param::BackgroundMode::Skysphere;
        }
        source.clear();
        source.seekg(0, std::ios::beg);
        if (restore_popspa && !popspa_optimizer_)
            initialize_popspa_optimizer();
        // Only allocate skysphere buffers when loading a skysphere checkpoint or Skysphere mode is selected.
        if (params_.optimization.bg_mode == lfs::core::param::BackgroundMode::Skysphere || has_skybox_block)
            ensure_skybox();
        auto result = lfs::training::load_checkpoint(
            source, source_bytes, *strategy_, params_,
            bilateral_grid_.get(), ppisp_.get(),
            ppisp_controller_pool_.get(),
            splat_tensor_allocator_, source_name, preloaded_model,
            restore_popspa ? &popspa_controller_ : nullptr,
            restore_popspa ? popspa_optimizer_.get() : nullptr, calibration_correction_.get(), skybox_.get());
        if (!result) {
            return result;
        }
        if (train_dataset_) {
            if (auto mask_result = validate_masks(); !mask_result) {
                return std::unexpected(mask_result.error());
            }
        }
        // The checkpoint committed its PPISP weights, even if later model setup fails.
        reset_evaluation_appearance();
        {
            std::lock_guard lock(params_mutex_);
            depth_anchor_seed_ = params_.depth_anchor_seed_v1;
        }
        temporal_range_ = checkpoint_range;
        if (checkpoint_range)
            strategy_->get_model().temporal_time_range = checkpoint_range;
        adopt_legacy_view_uids();
        if (!params_.optimization.calibration_correction)
            calibration_correction_.reset();
        const bool skybox_restored =
            has_skybox_block && skybox_ &&
            (skybox_->step_count() > 0 || skybox_->has_sky_prior() ||
             skybox_->has_residual_map() || skybox_->is_closed_black());
        resolve_skybox_state_after_load(saved_enclosed, skybox_restored);
        if (ppisp_) {
            const bool lidar_exposure =
                params_.optimization.use_exposure_correction && params_.optimization.use_lidar_priors;
            if (params_.optimization.use_exposure_correction) {
                ppisp_->set_train_crf(false);
                if (lidar_exposure) {
                    ppisp_->set_sparse_frame_adam(true);
                    const double nf = static_cast<double>(std::max(1, ppisp_->num_frames()));
                    ppisp_->set_exposure_lr_scale(std::clamp(nf / 25.0, 2.0, 40.0));
                    ppisp_->set_color_lr_scale(std::clamp(nf / 150.0, 1.0, 6.0));
                }
            }
            configure_ppisp_vignetting();
            ppisp_exif_exposure_mean_ = ppisp_->exif_exposure_mean();
        }
        if (params_.resume_project && scene_) {
            const auto disabled =
                scene_->getTrainingDisabledCameraUids();
            params_.disabled_camera_uids.assign(
                disabled.begin(), disabled.end());
        }
        {
            std::unique_lock<std::shared_mutex> render_lock(render_mutex_);
            if (auto storage_result = ensureModelTensorAllocatorStorage(
                    strategy_->get_model(), "checkpoint load");
                !storage_result) {
                return std::unexpected(storage_result.error());
            }
            apply_frozen_ranges_to_optimizer(strategy_->get_model(), strategy_->get_optimizer());
            if (popspa_optimizer_)
                apply_frozen_ranges_to_optimizer(strategy_->get_model(), *popspa_optimizer_, 0.0f);
            noise_infill_row_count_.store(noise_infill_rows(strategy_->get_model()), std::memory_order_relaxed);
        }
        popspa_dataset_validated_ = false;
        if (params_.optimization.enable_sparsity) {
            const size_t stop_refine_limit = static_cast<size_t>(std::max(0, get_regular_iterations()));
            if (params_.optimization.stop_refine > stop_refine_limit) {
                LOG_WARN("Sparsity: clamping stop_refine from {} to {} after checkpoint load",
                         params_.optimization.stop_refine, stop_refine_limit);
                params_.optimization.stop_refine = stop_refine_limit;
            }
        }
        sync_strategy_optimization_params();

        // A lower --max-cap than the checkpoint holds: the random cut a fresh run makes, now that the rows' state is loaded.
        if (!popspa_controller_.is_initialized()) {
            if (const auto over = rows_over_cap(strategy_->get_model(),
                                                with_noise_outside_cap(params_.optimization, &strategy_->get_model()).max_cap)) {
                LOG_WARN("Max cap ({}) is less than the {} splats of the checkpoint, randomly removing the rest",
                         params_.optimization.max_cap, strategy_->get_model().visible_count());
                std::unique_lock model_lock(model_access_mutex_);
                waitForModelReaders();
                strategy_->remove_gaussians(*over);
                syncTrainingSceneTopology(scene_, strategy_->get_model());
            }
        }

        current_iteration_ = *result;
        popspa_completed_iteration_.store(popspa_controller_.is_initialized() ? *result : -1, std::memory_order_release);

        LOG_INFO("Restored training state from checkpoint at iteration {}", *result);
        return result;
    }

} // namespace lfs::training
