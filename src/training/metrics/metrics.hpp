/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "../dataset.hpp"
#include "core/error.hpp"
#include "core/nn/models/lpips.hpp"
#include "core/nn/weight_file.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "lfs/training/ops/gsplat.hpp"
#include "lfs/training/ops/loss.hpp"
#include "lfs/training/ops/raster.hpp"
#include "training/optimizer/render_output.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace lfs::io {
    class MaskDirCache;
}

namespace lfs::training {

    // Peak Signal-to-Noise Ratio
    class PSNR {
    public:
        explicit PSNR(const float data_range = 1.0f) : data_range_(data_range) {
        }

        float compute(const lfs::core::Tensor& pred, const lfs::core::Tensor& target,
                      const lfs::core::Tensor& mask = {}, float* mean_squared_error = nullptr) const;

    private:
        const float data_range_;
    };

    // Structural Similarity Index (using LibTorch-free kernels)
    class SSIM {
    public:
        SSIM(bool apply_valid_padding = true);

        void set_ops(const lfs::gpu_ops::PhotometricOps* ops) { ops_ = ops; }

        float compute(const lfs::core::Tensor& pred, const lfs::core::Tensor& target,
                      const lfs::core::Tensor& mask = {});

        // Preserve complete-window scoring where available; normalize partial windows. Complete windows read the
        // unmasked SSIM map, which shared_map keeps across calls on the same image pair when given.
        float compute_evaluation(const lfs::core::Tensor& pred, const lfs::core::Tensor& target,
                                 const lfs::core::Tensor& mask, bool complete_windows_only,
                                 std::string_view camera_name, lfs::core::Tensor* shared_map = nullptr);

        // Per-pixel SSIM [N, C, H, W] with partial windows at the border. The next call overwrites it.
        [[nodiscard]] lfs::core::Tensor map(const lfs::core::Tensor& pred, const lfs::core::Tensor& target);

    private:
        const lfs::gpu_ops::PhotometricOps& ops();
        float compute_impl(const lfs::core::Tensor& pred, const lfs::core::Tensor& target,
                           const lfs::core::Tensor& mask, bool normalize_windows,
                           lfs::core::Tensor* shared_map = nullptr);
        bool apply_valid_padding_;
        const lfs::gpu_ops::PhotometricOps* ops_ = nullptr;
        lfs::gpu_ops::PhotoSaved saved_{};
    };

    // How solid a render is over its scored pixels. The transmittance is the light that passes through the whole model.
    struct RenderCoverage {
        float mean_alpha = 0.0f;
        float mean_transmittance = 0.0f;
        float frac_alpha_lt_99 = 0.0f;
        float frac_alpha_lt_90 = 0.0f;

        static constexpr std::string_view kCsvColumns = "mean_alpha,mean_transmittance,frac_alpha_lt_99,frac_alpha_lt_90";
        [[nodiscard]] std::array<float, 4> csv_values() const {
            return {mean_alpha, mean_transmittance, frac_alpha_lt_99, frac_alpha_lt_90};
        }
        [[nodiscard]] std::string to_string() const {
            return std::format("alpha: mean {:.4f}, light through {:.3f}%, <0.99: {:.2f}%, <0.90: {:.2f}%",
                               mean_alpha, 100.0f * mean_transmittance, 100.0f * frac_alpha_lt_99,
                               100.0f * frac_alpha_lt_90);
        }
    };

    // Opacity of the live splats of the evaluated model, without deleted rows and noise infill.
    struct SplatOpacityStats {
        float mean_opacity = 0.0f;
        float frac_gt_90 = 0.0f;
        float frac_gt_99 = 0.0f;
        float frac_lt_30 = 0.0f;

        static constexpr std::string_view kCsvColumns =
            "splat_mean_opacity,splat_frac_gt_90,splat_frac_gt_99,splat_frac_lt_30";
        [[nodiscard]] std::array<float, 4> csv_values() const {
            return {mean_opacity, frac_gt_90, frac_gt_99, frac_lt_30};
        }
        [[nodiscard]] std::string to_string() const {
            return std::format("splat opacity: mean {:.4f}, >0.90: {:.2f}%, >0.99: {:.2f}%, <0.30: {:.2f}%",
                               mean_opacity, 100.0f * frac_gt_90, 100.0f * frac_gt_99, 100.0f * frac_lt_30);
        }
    };

    // Scores of one pixel set listed in eval_mask_report.
    struct MaskSetMetrics {
        std::optional<float> psnr;
        std::optional<float> ssim;
        std::optional<float> lpips;
        std::optional<float> flip;
        float evaluated_pixel_fraction = 0.0f;
        std::string skipped_reason;
        // With calibration correction, the headline set's scores after aligning the render onto the photograph.
        std::optional<float> psnr_aligned;
        std::optional<float> ssim_aligned;
        std::optional<float> lpips_aligned;
        std::optional<RenderCoverage> coverage; // Headline set only
    };

    // The scores of every scored pixel set, the headline set's included.
    struct PixelSetScores {
        std::array<std::optional<MaskSetMetrics>, lfs::core::param::kEvalPixelSets.size()> by_set;

        [[nodiscard]] std::optional<MaskSetMetrics>& operator[](const lfs::core::param::EvalPixelSet set) {
            return by_set[static_cast<size_t>(set)];
        }
        [[nodiscard]] const std::optional<MaskSetMetrics>& operator[](const lfs::core::param::EvalPixelSet set) const {
            return by_set[static_cast<size_t>(set)];
        }
        [[nodiscard]] bool any() const {
            return std::ranges::any_of(by_set, [](const auto& set) { return set.has_value(); });
        }
    };

    // Key of a pixel set's object in per_image_metrics.json and compare.json.
    [[nodiscard]] inline constexpr std::string_view pixel_set_json_key(const lfs::core::param::EvalPixelSet set) {
        return set == lfs::core::param::EvalPixelSet::Mask ? "masked" : lfs::core::param::eval_pixel_set_name(set);
    }

    [[nodiscard]] inline constexpr std::string_view pixel_set_label(const lfs::core::param::EvalPixelSet set) {
        switch (set) {
        case lfs::core::param::EvalPixelSet::Mask:
            return "Mask";
        case lfs::core::param::EvalPixelSet::Unmasked:
            return "Unmasked";
        case lfs::core::param::EvalPixelSet::Inverted:
            return "Inverted";
        }
        return "Mask";
    }

    struct ViewMetrics {
        int index = 0;
        std::string image_name;
        int width = 0;
        int height = 0;
        std::optional<float> psnr;
        std::optional<float> ssim;
        std::optional<float> lpips;
        std::optional<float> flip;
        bool masked = false;
        int bit_depth = 8;
        float evaluated_pixel_fraction = 0.0f;
        bool validity_mask_applied = false;
        std::string skipped_reason;
        PixelSetScores sets;
        // With calibration correction, the scores after aligning the render onto the photograph.
        std::optional<float> psnr_aligned;
        std::optional<float> ssim_aligned;
        std::optional<float> lpips_aligned;
        std::optional<RenderCoverage> coverage; // Of the headline pixels; empty for renders without alpha
    };

    struct EvalMetrics {
        float psnr = 0.0f;
        float ssim = 0.0f;
        std::optional<float> lpips;
        std::optional<float> flip;
        float elapsed_time = 0.0f;
        int num_gaussians = 0;
        int iteration = 0;
        bool valid = false;
        bool cancelled = false;
        std::optional<float> normal_angle_deg;
        std::optional<float> depth_absrel;
        float bias_r = 0.0f;
        float bias_g = 0.0f;
        float bias_b = 0.0f;
        float bias_corr_r = 0.0f;
        float bias_corr_g = 0.0f;
        float bias_corr_b = 0.0f;
        // With scored pixel sets, the fields above are the headline set's.
        lfs::core::param::EvalPixelSet headline = lfs::core::param::EvalPixelSet::Mask;
        PixelSetScores sets;
        std::vector<ViewMetrics> views;
        // With calibration correction, the mean scores after aligning each render onto its photograph; the scores
        // above stay the plain ones.
        std::optional<float> psnr_aligned;
        std::optional<float> ssim_aligned;
        std::optional<float> lpips_aligned;
        std::string alignment_summary;
        std::optional<RenderCoverage> coverage; // Mean over the views
        std::optional<SplatOpacityStats> splat_opacity;

        [[nodiscard]] std::string to_string() const {
            if (cancelled) {
                return "Evaluation stopped";
            }
            if (!valid) {
                return "No valid evaluation images";
            }
            std::stringstream ss;
            ss << std::fixed << std::setprecision(4);
            if (sets.any())
                ss << pixel_set_label(headline) << " ";
            ss << "PSNR: " << psnr
               << ", SSIM: " << ssim;
            if (lpips && std::isfinite(*lpips)) {
                ss << ", LPIPS: " << *lpips;
            }
            if (flip && std::isfinite(*flip)) {
                ss << ", FLIP: " << *flip;
            }
            ss << ", Time: " << elapsed_time << "s/image"
               << ", #GS: " << num_gaussians
               << ", bias=(" << bias_r << "," << bias_g << "," << bias_b << ")"
               << ", bias_corr=(" << bias_corr_r << "," << bias_corr_g << "," << bias_corr_b << ")";
            if (normal_angle_deg && std::isfinite(*normal_angle_deg)) {
                ss << ", normal_angle_deg: " << *normal_angle_deg;
            }
            if (depth_absrel && std::isfinite(*depth_absrel)) {
                ss << ", depth_absrel: " << *depth_absrel;
            }
            if (coverage)
                ss << ", " << coverage->to_string();
            if (splat_opacity)
                ss << ", " << splat_opacity->to_string();
            return ss.str();
        }

        // "PSNR: ..., SSIM: ..., LPIPS: ..." of the aligned scores, empty without them.
        [[nodiscard]] std::string aligned_scores() const {
            if (!psnr_aligned && !ssim_aligned && !lpips_aligned)
                return {};
            const auto score = [](const std::optional<float>& value) {
                return value && std::isfinite(*value) ? std::format("{:.4f}", *value) : std::string("-");
            };
            return std::format("PSNR: {}, SSIM: {}, LPIPS: {}", score(psnr_aligned), score(ssim_aligned),
                               score(lpips_aligned));
        }

        [[nodiscard]] std::vector<std::string> mask_set_summaries() const {
            const auto score = [](const std::optional<float>& value) {
                return value && std::isfinite(*value) ? std::format("{:.4f}", *value) : std::string("-");
            };
            std::vector<std::string> lines;
            for (const auto pixel_set : lfs::core::param::kEvalPixelSets) {
                const auto& set = sets[pixel_set];
                if (set && pixel_set != headline)
                    lines.push_back(std::format("{} PSNR: {}, SSIM: {}, LPIPS: {}{}, pixels: {:.1f}%",
                                                pixel_set_label(pixel_set), score(set->psnr), score(set->ssim),
                                                score(set->lpips), set->flip ? ", FLIP: " + score(set->flip) : "",
                                                100.0f * set->evaluated_pixel_fraction));
            }
            return lines;
        }

        // The aligned scores and then the opacity columns are appended last, so the columns before them keep their
        // positions.
        static std::string to_csv_header(const bool aligned = false, const bool opacity = false) {
            return std::string("iteration,psnr,ssim,lpips,time_per_image,num_gaussians,normal_angle_deg,depth_absrel,bias_r,bias_g,bias_b,bias_corr_r,bias_corr_g,bias_corr_b,flip") +
                   (aligned ? ",psnr_aligned,ssim_aligned,lpips_aligned" : "") +
                   (opacity ? std::format(",{},{}", RenderCoverage::kCsvColumns, SplatOpacityStats::kCsvColumns) : "");
        }

        [[nodiscard]] std::string to_csv_row(const bool aligned = false, const bool opacity = false) const {
            std::stringstream ss;
            ss << iteration << ","
               << std::fixed << std::setprecision(6)
               << psnr << ","
               << ssim << ",";
            if (lpips && std::isfinite(*lpips)) {
                ss << *lpips;
            }
            ss << ","
               << elapsed_time << ","
               << num_gaussians << ",";
            if (normal_angle_deg && std::isfinite(*normal_angle_deg)) {
                ss << *normal_angle_deg;
            }
            ss << ",";
            if (depth_absrel && std::isfinite(*depth_absrel)) {
                ss << *depth_absrel;
            }
            ss << "," << bias_r << "," << bias_g << "," << bias_b
               << "," << bias_corr_r << "," << bias_corr_g << "," << bias_corr_b << ",";
            if (flip && std::isfinite(*flip)) {
                ss << *flip;
            }
            if (aligned) {
                for (const auto& score : {psnr_aligned, ssim_aligned, lpips_aligned}) {
                    ss << ",";
                    if (score && std::isfinite(*score))
                        ss << *score;
                }
            }
            if (opacity) {
                const auto append = [&ss](const auto& stats) {
                    using Stats = typename std::remove_cvref_t<decltype(stats)>::value_type;
                    const auto values = stats.value_or(Stats{}).csv_values();
                    for (const float value : values) {
                        ss << ",";
                        if (stats)
                            ss << value;
                    }
                };
                append(coverage);
                append(splat_opacity);
            }
            return ss.str();
        }
    };

    [[nodiscard]] lfs::core::Tensor image_for_metrics_and_save(const lfs::core::Tensor& image);
    // 8 or 16 quantizes to that integer grid, 32 (float references) only clamps to [0, 1].
    [[nodiscard]] lfs::core::Tensor image_for_metrics(const lfs::core::Tensor& image, int bit_depth);
    [[nodiscard]] int evaluation_bit_depth(const std::filesystem::path& reference,
                                           lfs::core::param::EvalBitDepth setting);

    struct EvaluationViewInputs {
        lfs::core::Tensor gt_image;
        lfs::core::Tensor user_mask;
        int source_width = 0;
        int source_height = 0;
        int bit_depth = 8;
    };

    struct EvaluationRenderResult {
        RenderOutput output;
        lfs::core::Tensor raw_image;
    };

    struct EvaluationRenderGeometry {
        int width = 0;
        int height = 0;
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
        bool undistorted = false;
    };

    struct PreparedEvaluationView {
        EvaluationViewInputs inputs;
        RenderOutput output;
        lfs::core::Tensor raw_image;
        // With calibration correction, output.image before it is put on the reference's grid, so the aligned scores
        // round their render once, after aligning it.
        lfs::core::Tensor unrounded_image;
        lfs::core::Tensor metric_mask;
        lfs::core::Tensor validity_mask; // [H,W] where the render warped to the source grid has a pixel
        EvaluationRenderGeometry render_geometry;
        bool validity_mask_applied = false;
        bool erode_ssim_mask = false;
        bool user_mask_applied = false;
    };

    struct EvaluationMesh {
        lfs::core::Tensor vertices; // [V,3] CUDA Float32 in the training world frame
        lfs::core::Tensor indices;  // [F,3] CUDA Int32
        float z_near = 0.0f;
        bool invert = false;
    };

    struct EvaluationPoints {
        lfs::core::Tensor means; // [N,3] GPU Float32 in the training world frame
        int radius = 2;
        int close = 3;
    };

    // A splat whose rendered coverage selects the evaluated pixels.
    struct EvaluationSplat {
        lfs::core::SplatData model; // GPU, SH degree 0, in the training world frame
        float opacity = 0.85f;      // rendered opacity a pixel needs to count as covered
    };

    struct EvaluationMaskSources {
        const EvaluationMesh* mesh = nullptr;
        const EvaluationPoints* points = nullptr;
        const lfs::io::MaskDirCache* folder = nullptr;
        const EvaluationSplat* splat = nullptr;
    };

    [[nodiscard]] lfs::Result<EvaluationMesh> load_evaluation_mesh(
        const std::filesystem::path& path, const std::array<float, 3>& training_origin);

    // A splat PLY moved into the training frame, kept with its geometry and opacity only.
    [[nodiscard]] lfs::Result<lfs::core::SplatData> load_evaluation_splat(
        const std::filesystem::path& path, const std::array<float, 3>& training_origin);

    // Positions [N,3] of a splat or point cloud PLY, moved into the training frame.
    [[nodiscard]] lfs::Result<lfs::core::Tensor> load_evaluation_points(
        const std::filesystem::path& path, const std::array<float, 3>& training_origin);

    // Closed box from 8 corners in the training frame, corner index bits = (x, y, z) side; selected exactly like a mesh.
    [[nodiscard]] EvaluationMesh make_evaluation_box(const std::array<std::array<float, 3>, 8>& corners, bool invert);
    [[nodiscard]] std::array<std::array<float, 3>, 8> axis_aligned_box_corners(
        const std::array<float, 6>& box, const std::array<float, 3>& training_origin);

    using EvaluationRenderFn =
        std::function<lfs::Result<EvaluationRenderResult>(lfs::core::Camera&, float)>;
    // Receives the dataset view and the camera to render it with, which differs once undistorted or resized.
    using EvaluationViewRenderFn =
        std::function<lfs::Result<EvaluationRenderResult>(lfs::core::Camera&, lfs::core::Camera&, float)>;

    // Renders warped into a distorted lens are made at this multiple of the warp's pinhole grid.
    inline constexpr int kEvaluationWarpSupersample = 2;

    // What MetricsEvaluator::evaluate_views scores against each view's reference image.
    struct EvaluationViewSource {
        EvaluationViewRenderFn render;
        int num_gaussians = 0;
        // Accumulated depth must be divided by alpha after matched resampling.
        bool depth_is_alpha_accumulated = false;
        // Images that exist at one size, like files, are warped at that size.
        int warp_supersample = kEvaluationWarpSupersample;
        std::filesystem::path image_dir;                                   // Where images are saved; empty = <output>/eval_step_<iteration>
        std::array<std::string, 2> image_labels{"Ground Truth", "Render"}; // Captions in saved images, left first
        bool report_scores = true;                                         // False: only the caller sees the scores, not the report or the GUI
        std::optional<SplatOpacityStats> splat_opacity;                    // Of the rendered model, for the report
    };

    [[nodiscard]] lfs::Error evaluation_error(std::string detail, lfs::core::SourceSite site);

    // SSIM counts only complete windows inside the mask; a mask without any keeps partial windows.
    [[nodiscard]] lfs::core::Tensor ssim_evaluation_mask(
        const lfs::core::Tensor& mask, bool complete_windows_only, std::string_view camera_name);

    [[nodiscard]] lfs::Result<PreparedEvaluationView> prepare_evaluation_view(
        lfs::core::Camera& camera,
        const lfs::core::param::TrainingParameters& params,
        const EvaluationRenderFn& render,
        const EvaluationViewInputs* cached_inputs = nullptr,
        lfs::io::PipelinedImageLoader* image_loader = nullptr,
        const EvaluationMaskSources& mask_sources = {},
        const lfs::core::Tensor& background = {},
        int warp_supersample = kEvaluationWarpSupersample,
        const std::shared_ptr<const lfs::io::video::CubeLut>& input_lut = nullptr);

    // A loader sized for decoding one evaluation image at a time.
    [[nodiscard]] std::unique_ptr<lfs::io::PipelinedImageLoader> make_eval_image_loader(
        const lfs::core::param::TrainingParameters& params);

    // Load parameters that decode path the way camera's reference image is decoded for evaluation, so identical
    // files score identically. undistort=false keeps the image in its own lens when the reference is undistorted.
    [[nodiscard]] lfs::io::LoadParams evaluation_load_params_like_reference(
        const std::filesystem::path& path, const lfs::core::Camera& camera,
        const lfs::core::param::TrainingParameters& params, bool undistort);

    // Alpha statistics over `pixels` ([H,W], empty = the whole image). Empty without an alpha plane of that size.
    [[nodiscard]] std::optional<RenderCoverage> render_coverage(const core::Tensor& rendered_alpha,
                                                                const core::Tensor& pixels, int height, int width);

    // Opacity statistics of the live splats from row `first_row` on.
    [[nodiscard]] std::optional<SplatOpacityStats> splat_opacity_stats(const core::SplatData& model, size_t first_row);

    [[nodiscard]] std::optional<float> mean_normal_angle_deg(
        const lfs::core::Tensor& rendered_normal,
        const lfs::core::Tensor& prior_normal,
        const lfs::core::Tensor& rendered_alpha, const float* prior_to_render = nullptr);

    struct DepthAbsRelSample {
        float u = 0.0f;
        float v = 0.0f;
        float true_depth = 0.0f;
    };

    // Depth of a camera-space point as the renderer writes it. Radial depth (GUT on native lenses) also covers
    // points behind the image plane, which a fisheye wider than 180 degrees sees.
    [[nodiscard]] std::optional<float> rendered_point_depth(float x, float y, float z, bool radial_depth);

    [[nodiscard]] std::optional<float> median_depth_absrel(
        const lfs::core::Tensor& rendered_depth,
        const std::vector<DepthAbsRelSample>& samples,
        const lfs::core::Tensor& rendered_alpha = {});

    // Configured evaluation steps a run with this last iteration never reaches.
    [[nodiscard]] std::vector<size_t> unreachable_eval_steps(const std::vector<size_t>& eval_steps,
                                                             size_t last_iteration);

    // Adds this step's result for one image to the per-image document, which maps
    // image names to their size and evaluations. An earlier entry for the same
    // step and split is replaced; entries stay sorted by step. With `pixel_sets` (the run scored extra pixel sets)
    // the scores of each set sit under its own key: masked, unmasked, inverted.
    [[nodiscard]] nlohmann::json add_view_evaluation(nlohmann::json document, const ViewMetrics& view, int step,
                                                     std::string_view split, bool pixel_sets);

    // Metrics reporter class
    class MetricsReporter {
    public:
        // `aligned_scores` adds the aligned score columns to a new metrics.csv; a file with rows keeps its columns.
        explicit MetricsReporter(const std::filesystem::path& output_dir, bool aligned_scores = false);

        void add_metrics(const EvalMetrics& metrics);

        // Adds every evaluated image to <output>/per_image_metrics.json.
        void write_view_evaluations(const EvalMetrics& metrics, std::string_view split) const;

        void write_training_config(const lfs::core::param::TrainingParameters& params) const;

        void save_report() const;

        [[nodiscard]] const std::filesystem::path& per_image_path() const { return per_image_path_; }

    private:
        const std::filesystem::path output_dir_;
        std::vector<EvalMetrics> all_metrics_;
        const std::filesystem::path csv_path_;
        const std::filesystem::path txt_path_;
        const std::filesystem::path per_image_path_;
        bool aligned_columns_ = false;
        bool opacity_columns_ = false;
        bool csv_has_rows_ = true;
    };

    // Main evaluator class that handles all metrics computation and visualization
    class MetricsEvaluator {
    public:
        explicit MetricsEvaluator(const lfs::core::param::TrainingParameters& params, bool defer_reporter = false);

        using AppearanceFn =
            std::function<lfs::core::Tensor(const lfs::core::Tensor& rgb_chw, const lfs::core::Camera& cam)>;

        void set_photometric(const lfs::gpu_ops::PhotometricOps* ops) {
            if (_ssim_metric) {
                _ssim_metric->set_ops(ops);
            }
        }

        // saved is the trainer's Fast state when evaluation runs on that thread.
        void set_fast(const lfs::gpu_ops::FastRasterOps* ops, lfs::gpu_ops::FastSaved* saved) {
            _fast_ops = ops;
            _fast_saved = saved;
        }

        void set_gsplat(const lfs::gpu_ops::GsplatRasterOps* ops, lfs::gpu_ops::GsplatSaved* saved) {
            _gsplat_ops = ops;
            _gsplat_saved = saved;
        }

        void set_appearance(AppearanceFn fn) { appearance_ = std::move(fn); }
        [[nodiscard]] bool has_appearance() const { return static_cast<bool>(appearance_); }

        // Per-pixel background [3, H, W] of a render of `render_camera` for the view of `reference`; an empty tensor
        // keeps the solid background.
        using BackgroundImageFn = std::function<lfs::core::Tensor(const lfs::core::Camera& reference,
                                                                  const lfs::core::Camera& render_camera)>;
        void set_background_image(BackgroundImageFn fn) { background_image_ = std::move(fn); }

        void set_lpips_weights_preparer(std::function<std::optional<core::nn::WeightFile>()> preparer) {
            _lpips_weights_preparer = std::move(preparer);
            _lpips_metric.reset();
            _lpips_load_attempted = false;
        }

        void set_eval_mesh(EvaluationMesh mesh) { _eval_mesh = std::move(mesh); }
        [[nodiscard]] const EvaluationMesh* eval_mesh() const { return _eval_mesh ? &*_eval_mesh : nullptr; }

        void set_eval_mask_folder(std::shared_ptr<const lfs::io::MaskDirCache> folder) {
            _eval_mask_folder = std::move(folder);
        }
        void set_eval_points(EvaluationPoints points) { _eval_points = std::move(points); }
        void set_eval_splat(EvaluationSplat splat) { _eval_splat = std::move(splat); }
        // Installs the configured eval_mask when it is a splat or point PLY, a mask folder, a box or a mesh, with
        // files in a frame whose origin is training_origin. False for masks that need the trained scene: the crop
        // box, the initial points and depth.
        [[nodiscard]] lfs::Result<bool> install_eval_mask_source(const std::array<float, 3>& training_origin);
        [[nodiscard]] EvaluationMaskSources mask_sources() const {
            return {.mesh = eval_mesh(),
                    .points = _eval_points ? &*_eval_points : nullptr,
                    .folder = _eval_mask_folder.get(),
                    .splat = _eval_splat ? &*_eval_splat : nullptr};
        }

        void set_normal_prior_decode(const lfs::core::Camera::NormalPriorDecode& decode) {
            _normal_prior_decode = decode;
        }

        // Check if evaluation is enabled
        bool is_enabled() const { return _params.optimization.enable_eval; }

        // Configured eval steps plus the final iteration
        bool should_evaluate(int iteration, int final_iteration) const;

        // Records the configuration the run trains with next to the per-image results
        void write_training_config(const lfs::core::param::TrainingParameters& params);

        // Main evaluation method
        EvalMetrics evaluate(const int iteration,
                             const lfs::core::SplatData& splatData,
                             std::shared_ptr<CameraDataset> val_dataset,
                             lfs::core::Tensor& background,
                             lfs::io::PipelinedImageLoader* image_loader = nullptr,
                             std::function<bool()> on_view_boundary = {});

        // Where a green infill's mesh sits relative to the training model.
        void set_training_origin(const std::array<float, 3>& origin) { _training_origin = origin; }

        // Scores what source.render returns for each view against the view's reference image.
        EvalMetrics evaluate_views(int iteration,
                                   std::shared_ptr<CameraDataset> val_dataset,
                                   const EvaluationViewSource& source,
                                   const lfs::core::Tensor& background,
                                   lfs::io::PipelinedImageLoader* image_loader = nullptr,
                                   std::function<bool()> on_view_boundary = {});

        // Save final report
        void save_report() {
            ensure_reporter();
            if (_reporter)
                _reporter->save_report();
        }

        // Print evaluation header
        void print_evaluation_header(const int iteration) const {
            std::cout << std::endl;
            std::cout << "[Evaluation at step " << iteration << "]" << std::endl;
        }

    private:
        std::array<float, 3> _training_origin{0.0f, 0.0f, 0.0f};
        [[nodiscard]] std::string_view evaluated_split() const {
            return _params.optimization.eval_all ? "train" : "test";
        }

        // Configuration
        const lfs::core::param::TrainingParameters _params;
        lfs::core::Camera::NormalPriorDecode _normal_prior_decode{};

        // Metrics
        std::unique_ptr<PSNR> _psnr_metric;
        std::unique_ptr<SSIM> _ssim_metric;
        std::optional<lfs::core::nn::models::Lpips> _lpips_metric;
        std::function<std::optional<core::nn::WeightFile>()> _lpips_weights_preparer;
        bool _lpips_load_attempted = false;
        void ensure_reporter();
        std::unique_ptr<MetricsReporter> _reporter;
        AppearanceFn appearance_;
        const lfs::gpu_ops::FastRasterOps* _fast_ops = nullptr;
        lfs::gpu_ops::FastSaved* _fast_saved = nullptr;
        lfs::gpu_ops::FastSaved _fast_owned{};
        const lfs::gpu_ops::GsplatRasterOps* _gsplat_ops = nullptr;
        lfs::gpu_ops::GsplatSaved* _gsplat_saved = nullptr;
        lfs::gpu_ops::GsplatSaved _gsplat_owned{};
        BackgroundImageFn background_image_;
        std::optional<EvaluationMesh> _eval_mesh;
        std::shared_ptr<const lfs::io::MaskDirCache> _eval_mask_folder;
        std::optional<EvaluationPoints> _eval_points;
        std::optional<EvaluationSplat> _eval_splat;
    };
} // namespace lfs::training
