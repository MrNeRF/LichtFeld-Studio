/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/argument_parser.hpp"
#include "core/environment.hpp"
#include "core/error.hpp"
#include "core/file_extensions.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/optimization_properties.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/property_registry.hpp"
#include "core/slam_capture_path.hpp"
#include "core/user_paths.hpp"
#include "io/exporter.hpp"
#include "io/project_path.hpp"
#include "io/splat_path.hpp"
#include <algorithm>
#include <any>
#include <args.hxx>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <nlohmann/json.hpp>
#include <optional>
#include <print>
#include <set>
#include <string_view>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#include <Windows.h>
#endif

namespace lfs::core::args {
    namespace {
        using enum OptimizationCliParseType;

        // Registry ranges are UI-clamp semantics; CLI acceptance is intentionally wider.
        constexpr std::array OPTIMIZATION_CLI_BINDINGS{
            OptimizationCliBinding{"--iter", "iterations", Integer, false, "; cannot be combined with --steps-scaler; setting it trains MRNF on its classic schedule instead of the automatic one"},
            OptimizationCliBinding{"--strategy", "strategy", String, false, "; legacy aliases: mnrf, lfs"},
            OptimizationCliBinding{"--sh-degree", "sh_degree", Integer},
            OptimizationCliBinding{"--sh-degree-interval", "sh_degree_interval", Integer},
            OptimizationCliBinding{"--morton-reorder-interval", "morton_reorder_interval", Integer},
            OptimizationCliBinding{"--max-cap", "max_cap", Integer},
            OptimizationCliBinding{"--min-opacity", "min_opacity", Float},
            OptimizationCliBinding{"--cropbox-lr-scale", "cropbox_lr_scale", Float},
            OptimizationCliBinding{"--cropbox-loss-weight", "cropbox_loss_weight", Float},
            OptimizationCliBinding{"--cropbox-growth-inside", "cropbox_growth_inside", Float},
            OptimizationCliBinding{"--crop", "crop_to_cropbox", Bool},
            OptimizationCliBinding{"--thin-structure-weight", "thin_structure_weight", Float},
            OptimizationCliBinding{"--late-lr-anneal", "late_lr_anneal", Float},
            OptimizationCliBinding{"--gradient-loss-weight", "gradient_loss_weight", Float},
            OptimizationCliBinding{"--densify-structure-weight", "densify_structure_weight", Float},
            OptimizationCliBinding{"--color-variance-weight", "color_variance_weight", Float},
            OptimizationCliBinding{"--color-variance-warmup-iters", "color_variance_warmup_iters", Integer},
            OptimizationCliBinding{"--opacity-decay-rendered-only", "opacity_decay_rendered_only", Bool},
            OptimizationCliBinding{"--no-opacity-decay-rendered-only", "opacity_decay_rendered_only", Bool, true},
            OptimizationCliBinding{"--steps-scaler", "steps_scaler", Float, false, "; cannot be combined with --iter"},
            OptimizationCliBinding{"--no-error-map", "use_error_map", Bool, true},
            OptimizationCliBinding{"--densify-error-map", "densify_error_map", Enum, false,
                                   "; values: ssim, ssim_cs"},
            OptimizationCliBinding{"--max-screen-share", "max_screen_share", Float},
            OptimizationCliBinding{"--screen-share-penalty", "screen_share_penalty", Float},
            OptimizationCliBinding{"--no-edge-map", "use_edge_map", Bool, true},
            OptimizationCliBinding{"--export-sky-shell", "export_sky_shell", Bool},
            OptimizationCliBinding{"--no-export-sky-shell", "export_sky_shell", Bool, true},
            OptimizationCliBinding{"--bg-mode", "bg_mode", Enum, false,
                                   "; values: solidcolor, modulation, image, random, skysphere, equirectangular", "solid_color", "solidcolor"},
            OptimizationCliBinding{"--bg-equirect-rotation", "bg_equirect_rotation", Float, false,
                                   "; degrees, disables automatic estimation"},
            OptimizationCliBinding{"--random", "random", Bool},
            OptimizationCliBinding{"--init-num-pts", "init_num_pts", Integer},
            OptimizationCliBinding{"--init-extent", "init_extent", Float},
            OptimizationCliBinding{"--init-mesh-resolution", "init_mesh_resolution", Integer},
            OptimizationCliBinding{"--noise-infill-mesh", "noise_infill_mesh", String},
            OptimizationCliBinding{"--mask-mode", "mask_mode", Enum, false,
                                   "; values: none, segment, ignore, segment_and_ignore, alpha_consistent"},
            OptimizationCliBinding{"--invert-masks", "invert_masks", Bool},
            OptimizationCliBinding{"--no-alpha-as-mask", "use_alpha_as_mask", Bool, true},
            OptimizationCliBinding{"--use-depth-loss", "use_depth_loss", Bool},
            OptimizationCliBinding{"--depth-loss-weight", "depth_loss_weight", Float},
            OptimizationCliBinding{"--depth-loss-mode", "depth_loss_mode", String},
            OptimizationCliBinding{"--no-depth-auto-generate", "depth_auto_generate", Bool, true},
            OptimizationCliBinding{"--surface-depth", "surface_consistent_depth", Bool},
            OptimizationCliBinding{"--no-surface-depth", "surface_consistent_depth", Bool, true},
            OptimizationCliBinding{"--lidar-depth-weight", "lidar_depth_weight", Float},
            OptimizationCliBinding{"--lidar-depth-late-floor", "lidar_depth_late_floor", Float},
            OptimizationCliBinding{"--use-normal-loss", "use_normal_loss", Bool},
            OptimizationCliBinding{"--no-normal-auto-generate", "normal_auto_generate", Bool, true},
            OptimizationCliBinding{"--normal-loss-weight", "normal_loss_weight", Float},
            OptimizationCliBinding{"--normal-prior-depth-weight", "normal_prior_depth_weight", Float},
            OptimizationCliBinding{"--normal-consistency-weight", "normal_consistency_weight", Float},
            OptimizationCliBinding{"--normal-flatten-weight", "normal_flatten_weight", Float},
            OptimizationCliBinding{"--normal-start-fraction", "normal_start_fraction", Float},
            OptimizationCliBinding{"--normal-end-fraction", "normal_end_fraction", Float},
            OptimizationCliBinding{"--ppisp-holdout-appearance", "ppisp_holdout_appearance", Enum},
            OptimizationCliBinding{"--normal-loss-space", "normal_loss_space", Enum},
            OptimizationCliBinding{"--profile", "training_profile", String},
            OptimizationCliBinding{"--schedule", "training_schedule", String, false,
                                   "; fast cannot be combined with --iter or --steps-scaler"},
            OptimizationCliBinding{"--flat-init", "flat_init", Bool},
            OptimizationCliBinding{"--flat-init-ratio", "flat_init_ratio", Float},
            OptimizationCliBinding{"--flat-init-tangent-scale", "flat_init_tangent_scale", Float},
            OptimizationCliBinding{"--max-flatness-ratio", "max_flatness_ratio", Float},
            OptimizationCliBinding{"--max-elongation-ratio", "max_elongation_ratio", Float},
            OptimizationCliBinding{"--use-lidar-priors", "use_lidar_priors", Bool},
            OptimizationCliBinding{"--lidar-solid-field", "lidar_solid_field", Bool},
            OptimizationCliBinding{"--no-lidar-solid-field", "lidar_solid_field", Bool},
            OptimizationCliBinding{"--lidar-solid-opacity", "lidar_solid_opacity", Float},
            OptimizationCliBinding{"--enable-sparsity", "enable_sparsity", Bool},
            OptimizationCliBinding{"--popspa-target-count", "popspa_target_count", Integer},
            OptimizationCliBinding{"--enable-mip", "mip_filter", Bool},
            OptimizationCliBinding{"--bilateral-grid", "use_bilateral_grid", Bool},
            OptimizationCliBinding{"--exposure-correction", "use_exposure_correction", Bool},
            OptimizationCliBinding{"--no-exposure-correction", "use_exposure_correction", Bool, true},
            OptimizationCliBinding{"--pose-opt", "pose_opt", Bool},
            OptimizationCliBinding{"--no-calibration-correction", "calibration_correction", Bool, true},
            OptimizationCliBinding{"--ppisp", "ppisp", Bool},
            OptimizationCliBinding{"--no-ppisp-exif-exposure", "ppisp_exposure_from_exif", Bool, true},
            OptimizationCliBinding{"--ppisp-controller", "ppisp_use_controller", Bool},
            OptimizationCliBinding{"--ppisp-freeze", "ppisp_freeze_from_sidecar", Bool},
            OptimizationCliBinding{"--gut", "gut", Bool},
            OptimizationCliBinding{"--eval", "enable_eval", Bool},
            OptimizationCliBinding{"--keep-all-checkpoints", "keep_all_checkpoints", Bool},
            OptimizationCliBinding{"--no-keep-all-checkpoints", "keep_all_checkpoints", Bool, true},
            OptimizationCliBinding{"--session-colors", "session_colors", Bool},
            OptimizationCliBinding{"--eval-all", "eval_all", Bool},
            OptimizationCliBinding{"--eval-flip", "eval_flip", Bool},
            OptimizationCliBinding{"--eval-green-infill", "eval_green_infill", Bool},
            OptimizationCliBinding{"--eval-space", "eval_space", Enum},
            OptimizationCliBinding{"--eval-bit-depth", "eval_bit_depth", Enum},
            OptimizationCliBinding{"--eval-mask", "eval_mask", String, false,
                                   ". Sources: mesh:<file> pixels covered by the mesh; bbox:x0,y0,z0,x1,y1,z1 pixels covered by the axis-aligned box with that minimum and maximum corner; cropbox pixels covered by the training model's crop box; masks:<folder> one mask per image, white pixels scored, found at the image's relative path in the folder, else by file name, as .png, .jpg, .jpeg, .mask.png or the image's own extension (a relative folder is resolved from the current directory); depth:near,far solid rendered pixels whose depth lies between near and far; points or points:radius,close pixels around the initial point cloud, each point drawn as a disk of radius pixels (default 2) with gaps up to twice close pixels filled (default 3); points:<file> the same around the points of a splat or point cloud PLY; splat:<file> pixels a splat PLY covers when rendered with its positions, sizes, rotations and opacities, counting pixels whose rendered opacity reaches --eval-mask-opacity; none clears a mask stored in a resumed project. Meshes, boxes, point files and splats use the dataset's coordinates"},
            OptimizationCliBinding{"--eval-mask-opacity", "eval_mask_opacity", Float, false,
                                   ". Applies to splat:<file> masks. A splat's edges fade out gradually, so the rendered opacity drops from 1 inside the subject to 0 outside over a few pixels; the cutoff picks where along that falloff the mask boundary lies. 0.5 includes a thin rim of background around the outline, 0.85 follows the outline of opaque subjects closely, and values near 1 start trimming the subject's edges"},
            OptimizationCliBinding{"--headless", "headless", Bool},
            OptimizationCliBinding{"--undistort", "undistort", Bool},
        };

        std::string optimization_default_display(
            const OptimizationCliBinding& binding,
            const prop::PropertyMeta& meta) {
            if (!meta.getter)
                throw std::runtime_error("Optimization property has no getter: " + meta.id);
            auto defaults = param::OptimizationParameters::mrnf_defaults();
            const auto ref = prop::PropertyObjectRef::cpp(&defaults);
            const auto value = meta.getter(ref);

            std::string display;
            switch (meta.type) {
            case prop::PropType::Bool:
                display = std::any_cast<bool>(value) ? "true" : "false";
                break;
            case prop::PropType::Int:
                display = std::format("{}", std::any_cast<int>(value));
                break;
            case prop::PropType::SizeT:
                display = std::format("{}", std::any_cast<size_t>(value));
                break;
            case prop::PropType::Float:
                display = std::format("{}", std::any_cast<float>(value));
                break;
            case prop::PropType::String:
                display = std::any_cast<std::string>(value);
                if (display.empty())
                    display = "none";
                break;
            case prop::PropType::Enum: {
                const int enum_value = std::any_cast<int>(value);
                const auto item = std::ranges::find_if(meta.enum_items, [enum_value](const auto& candidate) {
                    return candidate.value == enum_value;
                });
                if (item == meta.enum_items.end())
                    throw std::runtime_error("Invalid default for optimization enum: " + meta.id);
                display = item->wire_value.empty() ? item->identifier : item->wire_value;
                break;
            }
            default:
                throw std::runtime_error("Unsupported CLI metadata type for optimization property: " + meta.id);
            }

            if (!binding.registry_default_alias.empty() && display == binding.registry_default_alias)
                display = binding.cli_default_alias;
            return display;
        }
    } // namespace

    std::span<const OptimizationCliBinding> optimization_cli_bindings() {
        return OPTIMIZATION_CLI_BINDINGS;
    }

    std::string optimization_cli_help(const std::string_view flag) {
        param::ensure_optimization_properties_registered();
        const auto binding = std::ranges::find(OPTIMIZATION_CLI_BINDINGS, flag,
                                               &OptimizationCliBinding::flag);
        if (binding == OPTIMIZATION_CLI_BINDINGS.end())
            throw std::invalid_argument("Unknown optimization CLI flag: " + std::string(flag));

        const auto meta = prop::PropertyRegistry::instance().get_property(
            "optimization", std::string(binding->property_id));
        if (!meta)
            throw std::runtime_error("Missing optimization property for CLI flag: " + std::string(flag));

        return std::format("{}{}{} (default: {})",
                           binding->inverted ? "Disable: " : "",
                           meta->description,
                           binding->help_suffix,
                           optimization_default_display(*binding, *meta));
    }
} // namespace lfs::core::args

namespace {

    struct PortalValueReader {
        bool operator()(const std::string& name, const std::string& value, std::string& out) const {
            const auto first = value.find_first_not_of(" \t\r\n");
            if (first == std::string::npos || value[first] == '-')
                throw ::args::ParseError("Expected a value for " + name);
            out = value;
            return true;
        }
    };
    using PortalFlag = ::args::ValueFlag<std::string, PortalValueReader>;

    enum class ParseResult {
        Success,
        Help
    };

    const std::set<std::string> VALID_STRATEGIES = {"mcmc", "mrnf", "mnrf", "lfs", "igs+"};

    // Input paths are stored in projects and checkpoints, which may later be opened from another folder.
    std::filesystem::path absolute_input_path(const std::string& value) {
        const auto path = lfs::core::utf8_to_path(value);
        std::error_code error;
        auto absolute = std::filesystem::absolute(path, error);
        return error ? path : absolute.lexically_normal();
    }

    // Each value of an iteration-list flag (--eval-steps, --save-project-at-iter)
    // may hold several comma-separated iterations; the result is sorted and free
    // of duplicates.
    lfs::Result<std::vector<size_t>> parse_iteration_list(const std::vector<std::string>& values,
                                                          const std::string_view flag) {
        std::vector<size_t> steps;
        for (const auto& value : values) {
            std::string_view rest = value;
            while (true) {
                const auto comma = rest.find(',');
                auto token = rest.substr(0, comma);
                while (!token.empty() && std::isspace(static_cast<unsigned char>(token.front())))
                    token.remove_prefix(1);
                while (!token.empty() && std::isspace(static_cast<unsigned char>(token.back())))
                    token.remove_suffix(1);
                size_t step = 0;
                const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), step);
                if (token.empty() || error != std::errc{} || end != token.data() + token.size() || step == 0)
                    return lfs::make_error(lfs::ErrorInit{
                        .code = lfs::ErrorCode::InvalidArgument,
                        .domain = lfs::ErrorDomain::Core,
                        .user_message = std::format(
                            "Invalid {} '{}'. Use positive iterations, e.g. 1000,7000,30000", flag, value),
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    });
                steps.push_back(step);
                if (comma == std::string_view::npos)
                    break;
                rest.remove_prefix(comma + 1);
            }
        }
        std::ranges::sort(steps);
        steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
        return steps;
    }

    constexpr std::string_view EVAL_MASK_REPORT_HELP =
        "Pixel sets scored with the evaluation mask, as a comma list of mask (the mask), unmasked (every valid "
        "pixel, as without the mask) and inverted (the valid pixels outside the mask); only the listed sets are "
        "scored. The first set is the headline: its scores go to metrics.csv, the log and the GUI. Every listed set "
        "gets its own entry in per_image_metrics.json. Each view is rendered and its reference decoded once and SSIM "
        "reuses its full-image map; LPIPS and FLIP run once per set. Needs --eval-mask (default: mask)";

    // The list as given, without spaces.
    lfs::Result<std::string> parse_eval_mask_report(const std::string_view value) {
        const auto sets = lfs::core::param::parse_eval_pixel_sets(value);
        if (!sets || sets->empty())
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Core,
                .user_message = std::format("Invalid --eval-mask-report '{}': {}. Use a comma list of mask, unmasked "
                                            "and inverted, the headline set first, e.g. mask,unmasked,inverted",
                                            value, sets ? std::string("no set listed") : std::string(sets.error().user_message())),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        std::string list;
        for (const auto set : *sets)
            list += std::format("{}{}", list.empty() ? "" : ",", lfs::core::param::eval_pixel_set_name(set));
        return list;
    }

    const std::unordered_map<std::string, lfs::core::param::EvalSpace> EVAL_SPACES{
        {"distorted", lfs::core::param::EvalSpace::Distorted},
        {"undistorted", lfs::core::param::EvalSpace::Undistorted}};
    const std::unordered_map<std::string, lfs::core::param::EvalBitDepth> EVAL_BIT_DEPTHS{
        {"auto", lfs::core::param::EvalBitDepth::Auto},
        {"8", lfs::core::param::EvalBitDepth::Eight},
        {"16", lfs::core::param::EvalBitDepth::Sixteen},
        {"float", lfs::core::param::EvalBitDepth::Float}};

    lfs::Result<std::string> parse_eval_mask(const std::string_view spec) {
        constexpr std::string_view expected =
            "Expected mesh:<file>, bbox:x0,y0,z0,x1,y1,z1, cropbox, masks:<folder>, depth:near,far, points:radius,close, "
            "points:<file>, splat:<file> or none";
        const auto invalid = [&](std::string message) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Core,
                .user_message = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        };
        if (spec == "none")
            return std::string{};
        if (lfs::core::param::is_eval_mask_cropbox(spec))
            return std::string(spec);
        if (const auto file = lfs::core::param::eval_mask_splat_file(spec)) {
            const auto normalized = lfs::core::param::normalize_eval_mask(spec);
            std::error_code error;
            if (!lfs::core::native_fs::is_regular_file(
                    lfs::core::utf8_to_path(std::string(*lfs::core::param::eval_mask_splat_file(normalized))), error))
                return invalid(std::format("Evaluation splat file does not exist: {}", *file));
            return normalized;
        }
        if (const auto file = lfs::core::param::eval_mask_points_file(spec)) {
            const auto normalized = lfs::core::param::normalize_eval_mask(spec);
            std::error_code error;
            if (!lfs::core::native_fs::is_regular_file(
                    lfs::core::utf8_to_path(std::string(*lfs::core::param::eval_mask_points_file(normalized))), error))
                return invalid(std::format("Evaluation points file does not exist: {}", *file));
            return normalized;
        }
        if (lfs::core::param::is_eval_mask_points(spec)) {
            if (!lfs::core::param::parse_eval_mask_points(spec))
                return invalid(std::format(
                    "Invalid --eval-mask '{}'. Points need whole numbers radius,close with radius 0..32 and close 0..64",
                    spec));
            return lfs::core::param::normalize_eval_mask(spec);
        }
        if (lfs::core::param::is_eval_mask_depth(spec)) {
            if (!lfs::core::param::parse_eval_mask_depth(spec))
                return invalid(std::format(
                    "Invalid --eval-mask '{}'. A depth range needs near,far with 0 <= near < far", spec));
            return lfs::core::param::normalize_eval_mask(spec);
        }
        if (lfs::core::param::is_eval_mask_folder(spec)) {
            const auto normalized = lfs::core::param::normalize_eval_mask(spec);
            std::error_code error;
            if (lfs::core::param::eval_mask_folder(spec).empty() ||
                !lfs::core::native_fs::is_directory(
                    lfs::core::utf8_to_path(std::string(lfs::core::param::eval_mask_folder(normalized))), error))
                return invalid(std::format("Evaluation mask folder does not exist: {}", spec.substr(6)));
            return normalized;
        }
        if (lfs::core::param::is_eval_mask_box(spec)) {
            if (!lfs::core::param::parse_eval_mask_box(spec))
                return invalid(std::format(
                    "Invalid --eval-mask '{}'. A box needs six numbers x0,y0,z0,x1,y1,z1 with each minimum below its maximum",
                    spec));
            return lfs::core::param::normalize_eval_mask(spec);
        }
        const auto separator = spec.find(':');
        const auto source = separator == std::string_view::npos
                                ? spec
                                : spec.substr(0, separator);
        if (source != "mesh")
            return invalid(std::format("Invalid --eval-mask source '{}'. {}", source, expected));
        if (separator == std::string_view::npos || separator + 1 == spec.size())
            return invalid(std::format("Invalid --eval-mask. {}", expected));
        const auto path = lfs::core::param::normalize_eval_mask(spec.substr(separator + 1));
        std::error_code error;
        if (!lfs::core::native_fs::is_regular_file(lfs::core::utf8_to_path(path), error))
            return invalid(std::format("Evaluation mesh file does not exist: {}", path));
        return path;
    }

    std::optional<lfs::core::param::BackgroundMode> parse_bg_mode(const std::string& mode) {
        using lfs::core::param::BackgroundMode;
        if (mode == "solidcolor")
            return BackgroundMode::SolidColor;
        if (mode == "modulation")
            return BackgroundMode::Modulation;
        if (mode == "image")
            return BackgroundMode::Image;
        if (mode == "random")
            return BackgroundMode::Random;
        if (mode == "skysphere")
            return BackgroundMode::Skysphere;
        if (mode == "equirectangular")
            return BackgroundMode::Equirectangular;
        return std::nullopt;
    }

    std::string_view trim_view(std::string_view value) {
        constexpr std::string_view whitespace = " \t\n\r\v\f";
        const auto first = value.find_first_not_of(whitespace);
        if (first == std::string_view::npos)
            return {};
        const auto last = value.find_last_not_of(whitespace);
        return value.substr(first, (last - first + 1));
    }

    std::optional<std::array<float, 3>> parse_bg_hex_color(std::string_view color) {
        if (color.size() != 7 || color[0] != '#')
            return std::nullopt;

        std::array<float, 3> values{};
        for (size_t i = 0; i < values.size(); ++i) {
            int channel = 0;
            auto [ptr, ec] = std::from_chars(color.data() + 1 + i * 2, color.data() + 1 + i * 2 + 2, channel, 16);
            if (ec != std::errc() || ptr != color.data() + 1 + i * 2 + 2)
                return std::nullopt;
            values[i] = static_cast<float>(channel) / 255.0f;
        }

        return values;
    }

    std::optional<std::array<float, 3>> parse_bg_rgb_color(std::string_view color) {
        if (color.size() < 7 || color.front() != '(' || color.back() != ')')
            return std::nullopt;

        std::array<float, 3> values{};
        std::string_view inner = color.substr(1, color.size() - 2);

        for (size_t i = 0; i < values.size(); ++i) {
            auto comma_pos = inner.find(',');
            if (i < 2 && comma_pos == std::string_view::npos)
                return std::nullopt;
            if (i == 2 && comma_pos != std::string_view::npos)
                return std::nullopt;

            std::string_view token = inner.substr(0, comma_pos);
            token = trim_view(token);

            int channel = 0;
            auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), channel);
            if (ec != std::errc() || ptr != token.data() + token.size() || channel < 0 || channel > 255)
                return std::nullopt;

            values[i] = static_cast<float>(channel) / 255.0f;
            if (i < 2) {
                inner.remove_prefix(comma_pos + 1);
            }
        }

        return values;
    }

    std::optional<std::array<float, 3>> parse_bg_color(const std::string& color) {
        const auto trimmed = trim_view(color);
        if (auto value = parse_bg_hex_color(trimmed))
            return value;
        if (auto value = parse_bg_rgb_color(trimmed))
            return value;
        return std::nullopt;
    }

    std::expected<std::vector<bool>, std::string> parse_add_splat_freeze_modifiers(
        const std::vector<std::string>& args) {
        std::vector<bool> freeze;
        for (size_t i = 1; i < args.size(); ++i) {
            const auto& arg = args[i];
            if (arg == "--add-splat") {
                if (i + 1 >= args.size()) {
                    return std::unexpected("--add-splat requires a path");
                }
                const bool frozen = (i + 2 < args.size() && args[i + 2] == "--freeze");
                freeze.push_back(frozen);
                i += frozen ? 2 : 1;
                continue;
            }
            if (arg.starts_with("--add-splat=")) {
                const bool frozen = (i + 1 < args.size() && args[i + 1] == "--freeze");
                freeze.push_back(frozen);
                if (frozen) {
                    ++i;
                }
                continue;
            }
            if (arg == "--freeze") {
                return std::unexpected("--freeze must immediately follow --add-splat <path>");
            }
        }
        return freeze;
    }

    // Parse log level from string
    bool parse_log_level(const std::string& level_str, lfs::core::LogLevel& level, std::string& error) {
        std::string normalized = level_str;
        std::ranges::transform(normalized, normalized.begin(), [](const unsigned char value) {
            return static_cast<char>(std::tolower(value));
        });
        if (normalized == "trace")
            level = lfs::core::LogLevel::Trace;
        else if (normalized == "debug")
            level = lfs::core::LogLevel::Debug;
        else if (normalized == "info")
            level = lfs::core::LogLevel::Info;
        else if (normalized == "perf" || normalized == "performance")
            level = lfs::core::LogLevel::Performance;
        else if (normalized == "warn" || normalized == "warning")
            level = lfs::core::LogLevel::Warn;
        else if (normalized == "error")
            level = lfs::core::LogLevel::Error;
        else if (normalized == "critical")
            level = lfs::core::LogLevel::Critical;
        else if (normalized == "off")
            level = lfs::core::LogLevel::Off;
        else {
            error = std::format(
                "Invalid log level '{}'. Use: trace, debug, info, perf, warn, error, critical, off",
                level_str);
            return false;
        }
        return true;
    }

    struct SogFlags {
        ::args::ValueFlag<int> version, iterations, levels, chunk_count, chunk_min;
        ::args::ValueFlag<float> ratio, chunk_extent;

        explicit SogFlags(::args::Group& group)
            : version(group, "version", "SOG format version: 2 (legacy) or 3 (default)", {"sog-version"}),
              iterations(group, "iterations", "SOG k-means iterations (default: 10)", {"sog-iterations"}),
              levels(group, "value", "LOD levels including finest [1-8] (default: 4)", {"lod-levels"}),
              chunk_count(group, "value", "Target unit size in K gaussians (default: 512)", {"lod-chunk-count"}),
              chunk_min(group, "value", "Minimum extent split size in K gaussians (default: 8)", {"lod-chunk-min"}),
              ratio(group, "value", "LOD keep ratio (default: 0.5)", {"lod-ratio"}),
              chunk_extent(group, "value", "Leaf extent in world units (default: 16)", {"lod-chunk-extent"}) {}

        bool read(auto& params) {
            if (version)
                params.sog_version = ::args::get(version);
            if (iterations)
                params.sog_iterations = ::args::get(iterations);
            if (levels)
                params.lod_levels = ::args::get(levels);
            if (ratio)
                params.lod_ratio = ::args::get(ratio);
            if (chunk_count)
                params.lod_chunk_count = ::args::get(chunk_count);
            if (chunk_extent)
                params.lod_chunk_extent = ::args::get(chunk_extent);
            if (chunk_min)
                params.lod_chunk_min = ::args::get(chunk_min);
            return lfs::io::SsogSaveOptions{
                .version = params.sog_version,
                .lod_levels = params.lod_levels,
                .lod_ratio = params.lod_ratio,
                .chunk_count_k = params.lod_chunk_count,
                .chunk_extent = params.lod_chunk_extent,
                .chunk_min_k = params.lod_chunk_min,
                .kmeans_iterations = params.sog_iterations}
                .validate();
        }
    };

    struct LogLevelFlag {
        ::args::ValueFlag<std::string> level;
        explicit LogLevelFlag(::args::Group& group)
            : level(group, "level", "Log level (trace, debug, info, perf, warn, error, critical, off)", {"log-level"}) {}

        bool apply(std::string& error) {
            auto parsed = lfs::core::LogLevel::Info;
            if (level) {
                if (!parse_log_level(::args::get(level), parsed, error))
                    return false;
            } else if (const auto env = lfs::core::environment::value("LFS_LOG_LEVEL")) {
                if (!parse_log_level(std::string(*env), parsed, error))
                    return false;
            }
            lfs::core::Logger::get().init(parsed);
            return true;
        }
    };

    std::expected<void, std::string> apply_view_path(
        lfs::core::param::TrainingParameters& params, const std::string& view_path_str) {
        const std::filesystem::path view_path = lfs::core::utf8_to_path(view_path_str);

        if (!lfs::core::native_fs::exists(view_path)) {
            return std::unexpected(
                std::format("Path does not exist: {}", lfs::core::path_to_utf8(view_path)));
        }

        if (lfs::io::is_ssog_path(view_path) || lfs::io::is_lcc2_path(view_path)) {
            if (params.project_path) {
                return std::unexpected(
                    "ERROR: A .licht project cannot be combined with other --view files");
            }
            params.view_paths.push_back(view_path);
            return {};
        }

        constexpr std::array<std::string_view, 21> SUPPORTED_EXTENSIONS = {
            ".ply", ".sog", ".ssog", ".lcc2", ".spz", ".rad", ".resume", ".trigsbin", ".asog",
            ".usd", ".usda", ".usdc", ".usdz",
            ".obj", ".fbx", ".gltf", ".glb", ".stl", ".dae", ".3ds", ".blend"};
        const auto is_supported = [&](const std::filesystem::path& p) {
            auto ext = lfs::core::path_to_utf8(p.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            return std::ranges::find(SUPPORTED_EXTENSIONS, ext) != SUPPORTED_EXTENSIONS.end();
        };

        if (lfs::core::native_fs::is_directory(view_path)) {
            if (params.project_path) {
                return std::unexpected(
                    "ERROR: A .licht project cannot be combined with other --view files");
            }
            std::vector<std::filesystem::path> dir_paths;
            for (const auto& entry : lfs::core::native_fs::directory_iterator(view_path)) {
                if (lfs::core::native_fs::entry_is_regular_file(view_path, entry) && is_supported(entry.path())) {
                    dir_paths.push_back(lfs::core::native_fs::entry_path(view_path, entry.path()));
                }
            }
            std::ranges::sort(dir_paths);

            if (dir_paths.empty()) {
                return std::unexpected(std::format(
                    "No supported files found in: {}", lfs::core::path_to_utf8(view_path)));
            }
            params.view_paths.insert(params.view_paths.end(), dir_paths.begin(), dir_paths.end());
            LOG_DEBUG("Found {} view files in directory", dir_paths.size());
            return {};
        }

        auto extension = lfs::core::path_to_utf8(view_path.extension());
        std::ranges::transform(
            extension, extension.begin(),
            [](const unsigned char character) {
                return static_cast<char>(std::tolower(character));
            });
        if (extension == ".licht") {
            if (!lfs::io::project::isPublishedLichtPath(view_path)) {
                return std::unexpected(
                    lfs::io::project::unpublishedLichtUserMessage(view_path));
            }
            if (params.project_path || !params.view_paths.empty()) {
                return std::unexpected(
                    "ERROR: Only one .licht project can be opened with --view, and it cannot be combined with other view files");
            }
            params.project_path = view_path;
            return {};
        }
        if (!is_supported(view_path)) {
            return std::unexpected(std::format(
                "Unsupported file format: {}", lfs::core::path_to_utf8(view_path)));
        }
        if (params.project_path) {
            return std::unexpected(
                "ERROR: A .licht project cannot be combined with other --view files");
        }
        params.view_paths.push_back(view_path);
        return {};
    }

    constexpr const char* kMcpPortRangeError = "ERROR: --mcp-port must be between 1 and 65535";

    bool valid_mcp_port(const std::optional<int> mcp_port_val) {
        return !mcp_port_val || (*mcp_port_val >= 1 && *mcp_port_val <= 65535);
    }

    void apply_per_launch_ui_flags(
        lfs::core::param::TrainingParameters& params,
        const bool no_splash_flag,
        const std::optional<int> mcp_port_val) {
        if (mcp_port_val) {
            params.mcp_port = *mcp_port_val;
        }
#ifndef LFS_BUILD_PORTABLE
        if (no_splash_flag) {
            params.optimization.no_splash = true;
        }
#else
        (void)no_splash_flag;
#endif
    }

    std::optional<lfs::core::param::OutputFormat> parseFormat(const std::string& str) {
        using lfs::core::param::OutputFormat;
        if (str == "ply" || str == ".ply")
            return OutputFormat::PLY;
        if (str == "ssog" || str == ".ssog")
            return OutputFormat::SSOG;
        if (str == "sog" || str == ".sog")
            return OutputFormat::SOG;
        if (str == "spz" || str == ".spz")
            return OutputFormat::SPZ;
        if (str == "html" || str == ".html")
            return OutputFormat::HTML;
        if (str == "usd" || str == ".usd")
            return OutputFormat::USD;
        if (str == "usda" || str == ".usda")
            return OutputFormat::USDA;
        if (str == "usdc" || str == ".usdc")
            return OutputFormat::USDC;
        if (str == "rad" || str == ".rad")
            return OutputFormat::RAD;
        if (str == "glb" || str == ".glb")
            return OutputFormat::GLB;
        return std::nullopt;
    }

    std::expected<std::vector<lfs::core::param::OutputFormat>, std::string> parseFormatList(const std::string& formats_str) {
        std::vector<lfs::core::param::OutputFormat> formats;
        size_t start = 0;
        while (start < formats_str.size()) {
            size_t end = formats_str.find(',', start);
            if (end == std::string::npos)
                end = formats_str.size();
            std::string token = formats_str.substr(start, end - start);
            const size_t first = token.find_first_not_of(" \t");
            const size_t last = token.find_last_not_of(" \t");
            if (first != std::string::npos && last != std::string::npos) {
                token = token.substr(first, last - first + 1);
            }
            if (!token.empty()) {
                auto fmt = parseFormat(token);
                if (!fmt) {
                    return std::unexpected(std::format("Invalid format '{}'. Use: ply, sog, ssog, spz, glb, html, usd, usda, usdc, rad", token));
                }
                if (std::ranges::find(formats, *fmt) == formats.end()) {
                    formats.push_back(*fmt);
                }
            }
            start = end + 1;
        }
        if (formats.empty()) {
            return std::unexpected("No output formats specified");
        }
        return formats;
    }

    // Runs resumed from another directory must still find the file.
    std::string input_lut_setting(const std::string& value) {
        std::string prefix = value.substr(0, std::string_view("builtin:").size());
        std::ranges::transform(prefix, prefix.begin(), [](const unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (value.empty() || prefix == "builtin:")
            return value;
        std::error_code ec;
        const auto absolute = std::filesystem::absolute(lfs::core::utf8_to_path(value), ec);
        return ec ? value : lfs::core::path_to_utf8(absolute.lexically_normal());
    }

    std::optional<std::string> validateOutputFormatSuffix(
        const std::filesystem::path& output_path,
        const lfs::core::param::OutputFormat format) {
        if (output_path.empty() || lfs::core::native_fs::is_directory(output_path)) {
            return std::nullopt;
        }

        auto extension = lfs::core::path_to_utf8(output_path.extension());
        std::transform(extension.begin(), extension.end(), extension.begin(),
                       [](const unsigned char c) {
                           return static_cast<char>(std::tolower(c));
                       });
        const auto expected_extension =
            lfs::core::param::output_format_extension(format);
        if (!extension.empty() && extension != expected_extension) {
            return std::format(
                "Output extension '{}' does not match selected format (expected '{}')",
                extension, expected_extension);
        }
        return std::nullopt;
    }

    std::optional<std::string> ensure_training_output_directory(const std::filesystem::path& path) {
        std::error_code ec;
        lfs::core::native_fs::create_directories(path, ec);
        if (ec)
            return std::format("Failed to create output directory '{}': {}", lfs::core::path_to_utf8(path), ec.message());
        return {};
    }

    std::expected<std::tuple<ParseResult, std::function<void()>>, std::string> parse_arguments(
        const std::vector<std::string>& args,
        lfs::core::param::TrainingParameters& params,
        const bool create_output_directory = true,
        const bool validate_only = false,
        const std::function<void(::args::ArgumentParser&)>& inspect = {}) {

        try {
            lfs::core::param::ensure_optimization_properties_registered();
            ::args::ArgumentParser parser(
                "LichtFeld Studio: High-performance CUDA implementation of 3D Gaussian Splatting algorithm.\n",
                "\nSUBCOMMANDS:\n"
                "convert -- Convert between .ply, .sog, .ssog, .spz, .usd/.usda/.usdc, .html\n"
                "voxelize -- Generate a .voxel.json/.voxel.bin collision pair, a collision mesh (.obj) or a Voxel Schematic (.schem)\n"
                "compare -- Score test images against reference images\n"
                "eval -- Score a finished model or splat file against its images\n"
                "mesh2splat -- Convert a mesh file to Gaussian splats\n"
                "mask-video -- Generate SAM2 masks for a video or extracted frames\n"
                "preprocess -- Generate depth and/or normal maps for an image dataset\n"
                "batch-train -- Train multiple Gaussian Splatting datasets sequentially\n"
                "plugin -- Manage plugins (create, check, list)\n"
                "\n"
                "Run '<subcommand> --help' for details.\n"
                "\n"
                "EXAMPLES:\n"
                "lichtfeld-studio -d ./data -o ./output\n"
                "lichtfeld-studio --headless -d ./data -o ./output --export ply\n"
                "lichtfeld-studio --slam -d ./capture -o ./colmap_out\n"
                "lichtfeld-studio --slam -d ./rig_videos -o ./colmap_out --slam-calibration ./rig.json\n"
                "lichtfeld-studio batch-train ./datasets/ -o ./outputs/ --strategy mrnf --iter 30000\n"
                "lichtfeld-studio batch-train --manifest batch.json\n"
                "lichtfeld-studio -v session.licht\n"
                "lichtfeld-studio --headless --resume session.licht\n"
                "lichtfeld-studio -d ./data -o ./output --save-project-at-iter 7000\n"
                "lichtfeld-studio --resume checkpoint.resume\n"
                "lichtfeld-studio --render-camera-path path.json --render-load model.ply --render-output out.mp4\n"
                "lichtfeld-studio -v model.ply\n"
                "lichtfeld-studio convert in.ply out.spz\n"
                "lichtfeld-studio compare plates/ renders/ -o scores\n"
                "lichtfeld-studio eval output/project.licht -o output/eval\n"
                "lichtfeld-studio mesh2splat model.obj -o model_splat.ply\n"
                "lichtfeld-studio preprocess ./data/scene --mode both\n"
                "lichtfeld-studio plugin create my_plugin\n"
                "\n"
                "ENVIRONMENT:\n"
                "LFS_LOG_LEVEL -- Set log level (trace/debug/info/perf/warn/error)\n");
            parser.helpParams.width = 240;

            // =============================================================================
            // MODE SELECTION
            // =============================================================================
            ::args::Group mode_group(parser, "MODE SELECTION:");
            ::args::HelpFlag help(mode_group, "help", "Display help menu", {'h', "help"});
            ::args::Flag version(mode_group, "version", "Display version information", {'V', "version"});
            ::args::ValueFlagList<std::string> view_ply(mode_group, "path", "View file(s). Pass one or more paths (e.g. -v a.ply b.ply) or repeat -v. Supports projects (.licht), splat (.ply, .sog, .ssog, .spz, .rad, .usd, .usda, .usdc, .usdz) and mesh (.obj, .fbx, .gltf, .glb, .stl) formats. If directory, loads all.", {'v', "view"});
            ::args::ValueFlag<std::string> resume_checkpoint(mode_group, "checkpoint", "Resume training from a .resume checkpoint or .licht project", {"resume"});
            ::args::ValueFlag<std::string> render_camera_path(mode_group, "path", "Render a JSON camera-keyframe path to video, headless (no GUI/window). Requires --render-load and --render-output; see RENDER PATH options.", {"render-camera-path"});
            ::args::Flag slam_only(mode_group, "slam", "Run headless SLAM pose estimation and export a COLMAP dataset to --output-path without 3DGS training", {"slam"});
            ::args::ValueFlag<double> slam_fps(mode_group, "fps", "SLAM processing frame rate in Hz (1..60, default 30)", {"slam-fps"});
            ::args::Flag slam_no_dense(mode_group, "slam-no-dense", "Skip learned dense depth during headless --slam (sparse tracking and trajectory only)", {"slam-no-dense"});
            ::args::Flag slam_sky_mask(mode_group, "slam-sky-mask", "Ignore sky keypoints during SLAM tracking (default: enabled when depth weights are present; exported 3DGS masks stay unchanged)", {"slam-sky-mask"});
            ::args::Flag slam_no_sky_mask(mode_group, "slam-no-sky-mask", "Disable automatic SLAM-internal sky keypoint filtering during --slam", {"slam-no-sky-mask"});
            ::args::Flag slam_deterministic(mode_group, "slam-deterministic", "Run SLAM mapping and loop closure synchronously on the tracking thread for deterministic reference runs", {"slam-deterministic"});
            ::args::ValueFlag<std::string> slam_packed_fisheye(mode_group, "layout", "Treat input video as packed dual circular fisheye ('side-by-side' or 'top-bottom') during --slam", {"slam-packed-fisheye"});
            ::args::Flag slam_reverse_packed_lenses(mode_group, "slam-reverse-packed-lenses", "Swap front/back lens order for --slam-packed-fisheye", {"slam-reverse-packed-lenses"});
            ::args::Flag slam_equirectangular(mode_group, "slam-equirectangular", "Treat input video as 360 equirectangular panorama during --slam (even without spherical container metadata)", {"slam-equirectangular"});
            ::args::ValueFlag<std::string> slam_color(mode_group, "transform", "Input color conversion for --slam: auto, original (default), hdr_to_sdr, builtin:<id> (gopro-gplog2, gopro-gplog, sony-slog3, panasonic-vlog, dji-dlog, dji-dlog-m, apple-log), or the path of a 3D .cube LUT", {"slam-color"});
            ::args::ValueFlag<std::string> slam_calibration(mode_group, "path", "Calibration JSON for the SLAM capture: single camera or multi-camera rig (matched by camera \"name\" or clip order)", {"slam-calibration"});
            ::args::ValueFlag<std::string> slam_floorplan(mode_group, "path", "Optional 2D floorplan PNG for metric localization during --slam", {"slam-floorplan"});
            ::args::ValueFlag<double> slam_floorplan_res(mode_group, "m/px", "Floorplan resolution in meters per pixel (default 0.01)", {"slam-floorplan-resolution"});
            ::args::Flag slam_sharp_spatial(mode_group, "slam-frame-select", "Enable sharp-only + spatially distinct pre-dataset keyframe selection on --slam export", {"slam-frame-select"});
            ::args::ValueFlag<float> slam_min_sharpness(mode_group, "ratio", "Minimum sharpness ratio vs median (0.0..1.5, default 0.80) for --slam-frame-select", {"slam-min-sharpness"});
            ::args::ValueFlag<float> slam_max_overlap(mode_group, "pct", "Maximum spatial-angular overlap % (0..100, default 70) for --slam-frame-select", {"slam-max-overlap"});
            ::args::ValueFlag<size_t> slam_max_frames(mode_group, "count", "Maximum proposed keyframes (0 = auto) for --slam-frame-select", {"slam-max-frames"});
            ::args::ValueFlag<float> slam_export_fps(mode_group, "fps", "Target extraction frame rate in fps (0.1..30, 0 = auto) for --slam-frame-select", {"slam-export-fps"});
            ::args::CompletionFlag completion(parser, {"complete"});

            // =============================================================================
            // TRAINING PATHS
            // =============================================================================
            ::args::Group paths_sep(parser, " ");
            ::args::Group paths_group(parser, "TRAINING PATHS:");
            ::args::ValueFlag<std::string> data_path(paths_group, "data_path", "Path to training data (dataset folder or untrained .licht) or a SLAM capture (.mp4, .mov, .insv, .osv, .mcap, .bag, or capture/image folder)", {'d', "data-path"});
            ::args::Flag temporal_training(paths_group, "temporal", "Train headless 4D splats from a capture manifest passed to --data-path.", {"temporal"});
            ::args::ValueFlag<std::string> output_path(paths_group, "output_path", "Directory for the project file and --export files", {'o', "output-path"});
            ::args::ValueFlag<std::string> output_name(paths_group, "output_name", "Name of the project file and --export files (default project.licht and splat_ITER)", {"output-name"});
            ::args::ValueFlag<std::string> config_file(paths_group, "config_file", "LichtFeldStudio config file (json)", {"config"});
            ::args::ValueFlag<std::string> init_path(paths_group, "path", "Initialize from a splat, point cloud or mesh file; a mesh must be in the dataset's coordinates and is converted to splats when training starts", {"init"});
            ::args::ValueFlagList<std::string> add_splats(paths_group, "path", "Append trained splat file(s) to the training model before optimizer initialization", {"add-splat"});
            ::args::CounterFlag freeze(paths_group, "freeze", "Freeze the immediately preceding --add-splat rows from optimizer gradients and densification", {"freeze"});
            ::args::ValueFlag<float> freeze_lr_scale(paths_group, "scale", "Learning-rate scale for frozen splats (0 = fully frozen, default; try 0.01-0.1 to let frozen splats absorb small appearance mismatch)", {"freeze-lr-scale"});
            ::args::Flag exclude_export(paths_group, "exclude_export", "Exclude frozen --add-splat rows from PLY exports", {"exclude-export"});
            ::args::Flag no_provenance(paths_group, "no-provenance", "Strip identifying metadata (export id, timestamps, training info) from outputs; a minimal build stamp is always embedded", {"no-provenance"});
            ::args::ValueFlag<std::string> export_formats(paths_group, "formats", "Also export the final trained splat next to project.licht: comma-separated ply, sog, ssog, spz, usd, usda, usdc, html, rad", {"export"});
            SogFlags sog_flags(paths_group);

            ::args::ValueFlag<std::string> import_cameras(paths_group, "path", "Import COLMAP cameras from sparse folder (no images required)", {"import-cameras"});

            // =============================================================================
            // RENDER PATH (used with --render-camera-path)
            // =============================================================================
            ::args::Group render_path_sep(parser, " ");
            ::args::Group render_path_group(parser, "RENDER PATH (used with --render-camera-path):");
            ::args::ValueFlag<std::string> render_load(render_path_group, "path", "Trained scene to render (.ply/.sog/.ssog/.spz or .resume checkpoint)", {"render-load"});
            ::args::ValueFlag<std::string> render_output(render_path_group, "path", "Output video file (.mp4)", {"render-output"});
            ::args::ValueFlag<int> render_width(render_path_group, "width", "Output width (default 1920)", {"render-width"});
            ::args::ValueFlag<int> render_height(render_path_group, "height", "Output height (default 1080)", {"render-height"});
            ::args::ValueFlag<int> render_fps(render_path_group, "fps", "Output framerate (default 30)", {"render-fps"});
            ::args::ValueFlag<int> render_crf(render_path_group, "crf", "Video quality, lower=better (default 18)", {"render-crf"});
            ::args::Group render_path_provenance_note(render_path_group, "  Metadata: videos always embed a minimal build stamp; --no-provenance strips identifying metadata");

            // =============================================================================
            // TRAINING PARAMETERS
            // =============================================================================
            ::args::Group training_sep(parser, " ");
            ::args::Group training_group(parser, "TRAINING PARAMETERS:");
            ::args::ValueFlag<uint32_t> iterations(training_group, "iterations", lfs::core::args::optimization_cli_help("--iter"), {'i', "iter"});
            ::args::ValueFlag<std::string> strategy(training_group, "strategy", lfs::core::args::optimization_cli_help("--strategy"), {"strategy"});
            ::args::ValueFlag<int> sh_degree(training_group, "sh_degree", lfs::core::args::optimization_cli_help("--sh-degree"), {"sh-degree"});
            ::args::ValueFlag<int> sh_degree_interval(training_group, "sh_degree_interval", lfs::core::args::optimization_cli_help("--sh-degree-interval"), {"sh-degree-interval"});
            ::args::ValueFlag<int> morton_reorder_interval(training_group, "morton_reorder_interval", lfs::core::args::optimization_cli_help("--morton-reorder-interval"), {"morton-reorder-interval"});
            ::args::ValueFlag<int> max_cap(training_group, "max_cap", lfs::core::args::optimization_cli_help("--max-cap"), {"max-cap"});
            ::args::ValueFlag<float> min_opacity(training_group, "min_opacity", lfs::core::args::optimization_cli_help("--min-opacity"), {"min-opacity"});
            ::args::ValueFlag<std::string> cropbox(training_group, "x0,y0,z0,x1,y1,z1", "Train with a region of interest: an enabled crop box on the training model with that minimum and maximum corner in the dataset's coordinates, set up when a headless run starts a fresh model. --cropbox-rotation turns it, --cropbox-loss-weight 0 ignores every pixel outside it and --crop keeps only the splats inside it", {"cropbox"});
            ::args::ValueFlag<std::string> cropbox_rotation(training_group, "rx,ry,rz", "Turn the --cropbox box about its centre, keeping its size, by rx, ry and rz degrees about the dataset's X, Y and Z axes, the frame of the --cropbox corners: the rotation Rx(rx)*Ry(ry)*Rz(rz), turning the box about Z first, then Y, then X. Without it the box stays axis-aligned. The GUI transform panel shows the box in the viewer's axes, with Y and Z flipped, so its Rotation fields show the same turn as rx+180, ry, rz rather than the same numbers", {"cropbox-rotation"});
            ::args::Flag crop(training_group, "crop", lfs::core::args::optimization_cli_help("--crop"), {"crop"});
            ::args::ValueFlag<float> cropbox_lr_scale(training_group, "scale", lfs::core::args::optimization_cli_help("--cropbox-lr-scale"), {"cropbox-lr-scale"});
            ::args::ValueFlag<float> cropbox_loss_weight(training_group, "weight", lfs::core::args::optimization_cli_help("--cropbox-loss-weight"), {"cropbox-loss-weight"});
            ::args::ValueFlag<float> cropbox_growth_inside(training_group, "share", lfs::core::args::optimization_cli_help("--cropbox-growth-inside"), {"cropbox-growth-inside"});
            ::args::ValueFlag<float> thin_structure_weight(training_group, "weight", lfs::core::args::optimization_cli_help("--thin-structure-weight"), {"thin-structure-weight"});
            ::args::ValueFlag<float> late_lr_anneal(training_group, "fraction", lfs::core::args::optimization_cli_help("--late-lr-anneal"), {"late-lr-anneal"});
            ::args::ValueFlag<float> gradient_loss_weight(training_group, "weight", lfs::core::args::optimization_cli_help("--gradient-loss-weight"), {"gradient-loss-weight"});
            ::args::ValueFlag<float> densify_structure_weight(training_group, "weight", lfs::core::args::optimization_cli_help("--densify-structure-weight"), {"densify-structure-weight"});
            ::args::ValueFlag<float> color_variance_weight(training_group, "weight", lfs::core::args::optimization_cli_help("--color-variance-weight"), {"color-variance-weight"});
            ::args::ValueFlag<int> color_variance_warmup_iters(training_group, "iterations", lfs::core::args::optimization_cli_help("--color-variance-warmup-iters"), {"color-variance-warmup-iters"});
            ::args::Flag opacity_decay_rendered_only(training_group, "enabled", lfs::core::args::optimization_cli_help("--opacity-decay-rendered-only"), {"opacity-decay-rendered-only"});
            ::args::Flag no_opacity_decay_rendered_only(training_group, "disabled", lfs::core::args::optimization_cli_help("--no-opacity-decay-rendered-only"), {"no-opacity-decay-rendered-only"});
            ::args::ValueFlag<float> steps_scaler(training_group, "steps_scaler", lfs::core::args::optimization_cli_help("--steps-scaler"), {"steps-scaler"});
            ::args::Flag pose_opt(training_group, "pose_opt", lfs::core::args::optimization_cli_help("--pose-opt"), {"pose-opt"});
            ::args::Flag no_calibration_correction(training_group, "no_calibration_correction", lfs::core::args::optimization_cli_help("--no-calibration-correction"), {"no-calibration-correction"});
            ::args::Flag no_error_map(training_group, "no_error_map", lfs::core::args::optimization_cli_help("--no-error-map"), {"no-error-map"});
            ::args::MapFlag<std::string, lfs::core::param::DensifyErrorMap> densify_error_map(
                training_group, "densify_error_map",
                lfs::core::args::optimization_cli_help("--densify-error-map"),
                {"densify-error-map"},
                std::unordered_map<std::string, lfs::core::param::DensifyErrorMap>{
                    {"ssim", lfs::core::param::DensifyErrorMap::Ssim},
                    {"ssim_cs", lfs::core::param::DensifyErrorMap::SsimCs}});
            ::args::ValueFlag<float> max_screen_share(training_group, "max_screen_share", lfs::core::args::optimization_cli_help("--max-screen-share"), {"max-screen-share"});
            ::args::ValueFlag<float> screen_share_penalty(training_group, "screen_share_penalty", lfs::core::args::optimization_cli_help("--screen-share-penalty"), {"screen-share-penalty"});
            ::args::ValueFlag<float> vis_opacity_entropy_reg(training_group, "weight", "Area-squared concave visible-footprint opacity sparsity weight (MRNF default: 0.9, 0 disables)", {"vis-opacity-entropy-reg"});
            ::args::ValueFlag<float> sky_nullspace_reg(training_group, "weight", "Sky-nullspace color-match opacity tie-breaker weight (MRNF default: 0.025, 0 disables)", {"sky-nullspace-reg"});
            ::args::ValueFlag<float> depth_coherence_reg(training_group, "weight", "Local truncated per-ray depth concentration weight (MRNF default: 0.05, 0 disables)", {"depth-coherence-reg"});
            ::args::Flag lidar_solid_field(training_group, "lidar_solid_field", lfs::core::args::optimization_cli_help("--lidar-solid-field"), {"lidar-solid-field"});
            ::args::Flag no_lidar_solid_field(training_group, "no_lidar_solid_field", lfs::core::args::optimization_cli_help("--no-lidar-solid-field"), {"no-lidar-solid-field"});
            ::args::ValueFlag<float> lidar_solid_opacity(training_group, "weight", lfs::core::args::optimization_cli_help("--lidar-solid-opacity"), {"lidar-solid-opacity"});
            ::args::Flag no_edge_map(training_group, "no_edge_map", lfs::core::args::optimization_cli_help("--no-edge-map"), {"no-edge-map"});
            ::args::Flag export_sky_shell(training_group, "export-sky-shell",
                                          lfs::core::args::optimization_cli_help("--export-sky-shell"), {"export-sky-shell"});
            ::args::Flag no_export_sky_shell(training_group, "no-export-sky-shell",
                                             lfs::core::args::optimization_cli_help("--no-export-sky-shell"), {"no-export-sky-shell"});
            ::args::ValueFlag<std::string> bg_mode(training_group, "mode", lfs::core::args::optimization_cli_help("--bg-mode"), {"bg-mode"});
            ::args::ValueFlag<std::string> bg_color(training_group, "color", "solidcolor background color as #RRGGBB or (R,G,B) with 0-255 channels (default: #000000)", {"bg-color"});
            ::args::ValueFlag<std::string> bg_image_path(training_group, "path", "Background image path (required when --bg-mode image or equirectangular)", {"bg-image-path"});
            ::args::ValueFlag<float> bg_equirect_rotation(training_group, "degrees", lfs::core::args::optimization_cli_help("--bg-equirect-rotation"), {"bg-equirect-rotation"});

            // =============================================================================
            // INITIALIZATION
            // =============================================================================
            ::args::Group init_sep(parser, " ");
            ::args::Group init_group(parser, "INITIALIZATION:");
            ::args::Flag random(init_group, "random", lfs::core::args::optimization_cli_help("--random"), {"random"});
            ::args::ValueFlag<int> init_num_pts(init_group, "init_num_pts", lfs::core::args::optimization_cli_help("--init-num-pts"), {"init-num-pts"});
            ::args::ValueFlag<float> init_extent(init_group, "init_extent", lfs::core::args::optimization_cli_help("--init-extent"), {"init-extent"});
            ::args::ValueFlag<int> init_mesh_resolution(init_group, "init_mesh_resolution", lfs::core::args::optimization_cli_help("--init-mesh-resolution"), {"init-mesh-resolution"});
            ::args::ValueFlag<std::string> noise_infill_mesh(init_group, "noise_infill_mesh", lfs::core::args::optimization_cli_help("--noise-infill-mesh"), {"noise-infill-mesh"});

            // =============================================================================
            // DATASET OPTIONS
            // =============================================================================
            ::args::Group dataset_sep(parser, " ");
            ::args::Group dataset_group(parser, "DATASET OPTIONS:");
            ::args::ValueFlag<std::string> images_folder(dataset_group, "images", "Images folder name", {"images"});
            ::args::ValueFlag<int> test_every(dataset_group, "test_every", "Use every Nth image as test", {"test-every"});
            ::args::MapFlag<std::string, int> resize_factor(dataset_group, "resize_factor",
                                                            "Resize resolution by factor: auto, 1, 2, 4, 8 (default: auto)",
                                                            {'r', "resize_factor"},
                                                            std::unordered_map<std::string, int>{
                                                                {"auto", 1},
                                                                {"1", 1},
                                                                {"2", 2},
                                                                {"4", 4},
                                                                {"8", 8}});
            ::args::ValueFlag<int> max_width(dataset_group, "max_width", "Max width of images in px; 0 disables the cap (default: 3840)", {"max-width"});
            ::args::ValueFlag<int> min_track_length(dataset_group, "min_track_length", "Minimum point track length for COLMAP sparse point import; 0 disables filtering", {"min-track-length"});
            ::args::ValueFlag<int> dataloader_seed(dataset_group, "seed", "Seed controlling training image shuffle order (non-negative integer, default: 42)", {"seed"});
            ::args::Flag no_cpu_cache(dataset_group, "no_cpu_cache", "Disable CPU memory caching (default: enabled)", {"no-cpu-cache"});
            ::args::Flag use_16bit(dataset_group, "use_16bit", "Train with 16-bit color images (HDR); caches losslessly as JPEG 2000 (default: 8-bit)", {"use-16bit"});
            ::args::ValueFlag<float> sharpen_amount(dataset_group, "amount", "Sharpen training images once as they are loaded and cached, 0 to 5: 0 = off, 0.25-0.5 = subtle, 1 = strong. Only brightness is sharpened; evaluation and the GT view keep the original photos (default: 0)", {"sharpen-amount"});
            ::args::MapFlag<std::string, lfs::core::SharpenKernel> sharpen_kernel(dataset_group, "kernel",
                                                                                  "Sharpening filter used when --sharpen-amount is above 0: usm = unsharp mask with --sharpen-radius; laplacian4 / laplacian8 = 3x3 kernel over the 4 or 8 neighbours, much stronger per amount (default: usm)",
                                                                                  {"sharpen-kernel"},
                                                                                  std::unordered_map<std::string, lfs::core::SharpenKernel>{
                                                                                      {"usm", lfs::core::SharpenKernel::Usm},
                                                                                      {"laplacian4", lfs::core::SharpenKernel::Laplacian4},
                                                                                      {"laplacian8", lfs::core::SharpenKernel::Laplacian8}});
            ::args::ValueFlag<float> sharpen_radius(dataset_group, "px", "Unsharp mask blur radius (Gaussian sigma) in pixels of the resized training image, 0.3 to 10: small values sharpen fine detail, large values broader edges; usm only (default: 1)", {"sharpen-radius"});
            ::args::ValueFlag<float> sharpen_threshold(dataset_group, "threshold", "Leave brightness differences below this value (0 to 1) unsharpened so flat areas and noise stay untouched; 0.01-0.02 suits noisy photos (default: 0)", {"sharpen-threshold"});
            ::args::ValueFlag<std::string> input_lut(dataset_group, "lut", "Convert the colors of all dataset images, evaluation and the GT view included, as they are loaded: builtin:<id> (gopro-gplog2, gopro-gplog, sony-slog3, panasonic-vlog, dji-dlog, dji-dlog-m, apple-log) for Log footage, or the path of a 3D .cube LUT", {"input-lut"});
            ::args::Flag undistort(dataset_group, "undistort", lfs::core::args::optimization_cli_help("--undistort"), {"undistort"});
            ::args::MapFlag<std::string, std::string> centralize(dataset_group, "mode",
                                                                 "Centralize dataset origin: off, by_pointcloud, by_cameras (default: off)",
                                                                 {"centralize"},
                                                                 std::unordered_map<std::string, std::string>{
                                                                     {"off", "off"},
                                                                     {"by_pointcloud", "by_pointcloud"},
                                                                     {"by_cameras", "by_cameras"}});

            // =============================================================================
            // MASK / DEPTH / NORMAL OPTIONS
            // =============================================================================
            ::args::Group mask_sep(parser, " ");
            ::args::Group mask_group(parser, "MASK / DEPTH / NORMAL OPTIONS:");
            ::args::MapFlag<std::string, lfs::core::param::MaskMode> mask_mode(mask_group, "mask_mode",
                                                                               lfs::core::args::optimization_cli_help("--mask-mode"),
                                                                               {"mask-mode"},
                                                                               std::unordered_map<std::string, lfs::core::param::MaskMode>{
                                                                                   {"none", lfs::core::param::MaskMode::None},
                                                                                   {"segment", lfs::core::param::MaskMode::Segment},
                                                                                   {"ignore", lfs::core::param::MaskMode::Ignore},
                                                                                   {"segment_and_ignore", lfs::core::param::MaskMode::SegmentAndIgnore},
                                                                                   {"alpha_consistent", lfs::core::param::MaskMode::AlphaConsistent}});
            ::args::Flag invert_masks(mask_group, "invert_masks", lfs::core::args::optimization_cli_help("--invert-masks"), {"invert-masks"});
            ::args::Flag no_alpha_as_mask(mask_group, "no_alpha_as_mask", lfs::core::args::optimization_cli_help("--no-alpha-as-mask"), {"no-alpha-as-mask"});
            ::args::ValueFlagList<std::string> camera_masks(
                mask_group, "[camera:]file",
                "Apply one static outline mask FILE to every image of CAMERA (camera subfolder, or COLMAP camera ID for flat datasets; omit CAMERA for all images), combined additively (pixel-wise min) with per-frame masks. Repeat per camera or to stack masks; --camera-mask=none clears remembered camera masks and skips the ones a dataset keeps in its camera_masks folder",
                {"camera-mask"});
            ::args::Flag use_depth_loss(mask_group, "use_depth_loss", lfs::core::args::optimization_cli_help("--use-depth-loss"), {"use-depth-loss"});
            ::args::ValueFlag<float> depth_loss_weight(mask_group, "depth_loss_weight", lfs::core::args::optimization_cli_help("--depth-loss-weight"), {"depth-loss-weight"});
            ::args::ValueFlag<std::string> depth_loss_mode(mask_group, "depth_loss_mode", lfs::core::args::optimization_cli_help("--depth-loss-mode"), {"depth-loss-mode"});
            ::args::Flag no_depth_auto_generate(mask_group, "no_depth_auto_generate", lfs::core::args::optimization_cli_help("--no-depth-auto-generate"), {"no-depth-auto-generate"});
            ::args::Flag surface_depth(mask_group, "surface_depth", lfs::core::args::optimization_cli_help("--surface-depth"), {"surface-depth"});
            ::args::Flag no_surface_depth(mask_group, "no_surface_depth", lfs::core::args::optimization_cli_help("--no-surface-depth"), {"no-surface-depth"});
            ::args::ValueFlag<float> lidar_depth_weight(mask_group, "lidar_depth_weight", lfs::core::args::optimization_cli_help("--lidar-depth-weight"), {"lidar-depth-weight"});
            ::args::ValueFlag<float> lidar_depth_late_floor(mask_group, "lidar_depth_late_floor", lfs::core::args::optimization_cli_help("--lidar-depth-late-floor"), {"lidar-depth-late-floor"});
            ::args::Flag use_normal_loss(mask_group, "use_normal_loss", lfs::core::args::optimization_cli_help("--use-normal-loss"), {"use-normal-loss"});
            ::args::Flag no_normal_auto_generate(mask_group, "no_normal_auto_generate", lfs::core::args::optimization_cli_help("--no-normal-auto-generate"), {"no-normal-auto-generate"});
            ::args::ValueFlag<float> normal_loss_weight(mask_group, "normal_loss_weight", lfs::core::args::optimization_cli_help("--normal-loss-weight"), {"normal-loss-weight"});
            ::args::ValueFlag<float> normal_prior_depth_weight(mask_group, "normal_prior_depth_weight", lfs::core::args::optimization_cli_help("--normal-prior-depth-weight"), {"normal-prior-depth-weight"});
            ::args::ValueFlag<float> normal_consistency_weight(mask_group, "normal_consistency_weight", lfs::core::args::optimization_cli_help("--normal-consistency-weight"), {"normal-consistency-weight"});
            ::args::ValueFlag<float> normal_flatten_weight(mask_group, "normal_flatten_weight", lfs::core::args::optimization_cli_help("--normal-flatten-weight"), {"normal-flatten-weight"});
            ::args::ValueFlag<float> normal_start_fraction(mask_group, "normal_start_fraction", lfs::core::args::optimization_cli_help("--normal-start-fraction"), {"normal-start-fraction"});
            ::args::ValueFlag<float> normal_end_fraction(mask_group, "normal_end_fraction", lfs::core::args::optimization_cli_help("--normal-end-fraction"), {"normal-end-fraction"});
            ::args::ValueFlag<std::string> normal_loss_space(mask_group, "normal_loss_space", lfs::core::args::optimization_cli_help("--normal-loss-space"), {"normal-loss-space"});
            ::args::ValueFlag<std::string> training_profile(mask_group, "profile", lfs::core::args::optimization_cli_help("--profile"), {"profile", "training-profile"});
            ::args::ValueFlag<std::string> training_schedule(mask_group, "schedule", lfs::core::args::optimization_cli_help("--schedule"), {"schedule", "training-schedule"});
            ::args::Flag flat_init(mask_group, "flat_init", lfs::core::args::optimization_cli_help("--flat-init"), {"flat-init"});
            ::args::ValueFlag<float> flat_init_ratio(mask_group, "flat_init_ratio", lfs::core::args::optimization_cli_help("--flat-init-ratio"), {"flat-init-ratio"});
            ::args::ValueFlag<float> flat_init_tangent_scale(mask_group, "flat_init_tangent_scale", lfs::core::args::optimization_cli_help("--flat-init-tangent-scale"), {"flat-init-tangent-scale"});
            ::args::ValueFlag<float> max_flatness_ratio(mask_group, "max_flatness_ratio", lfs::core::args::optimization_cli_help("--max-flatness-ratio"), {"max-flatness-ratio"});
            ::args::ValueFlag<float> max_elongation_ratio(mask_group, "max_elongation_ratio", lfs::core::args::optimization_cli_help("--max-elongation-ratio"), {"max-elongation-ratio"});
            ::args::Flag use_lidar_priors(mask_group, "use_lidar_priors", lfs::core::args::optimization_cli_help("--use-lidar-priors"), {"use-lidar-priors"});

            // =============================================================================
            // SPARSITY OPTIMIZATION
            // =============================================================================
            ::args::Group sparsity_sep(parser, " ");
            ::args::Group sparsity_group(parser, "SPARSITY OPTIMIZATION:");
            ::args::ValueFlag<int> popspa_target_count(sparsity_group, "popspa_target_count", lfs::core::args::optimization_cli_help("--popspa-target-count"), {"popspa-target-count"});
            ::args::Flag enable_sparsity(sparsity_group, "enable_sparsity", lfs::core::args::optimization_cli_help("--enable-sparsity"), {"enable-sparsity"});

            // =============================================================================
            // RENDERING OPTIONS
            // =============================================================================
            ::args::Group rendering_sep(parser, " ");
            ::args::Group rendering_group(parser, "RENDERING OPTIONS:");
            ::args::Flag enable_mip(rendering_group, "enable_mip", lfs::core::args::optimization_cli_help("--enable-mip"), {"enable-mip"});
            ::args::Flag use_bilateral_grid(rendering_group, "bilateral_grid", lfs::core::args::optimization_cli_help("--bilateral-grid"), {"bilateral-grid"});
            ::args::Flag use_exposure_correction(rendering_group, "exposure_correction", lfs::core::args::optimization_cli_help("--exposure-correction"), {"exposure-correction"});
            ::args::Flag no_exposure_correction(rendering_group, "no_exposure_correction", lfs::core::args::optimization_cli_help("--no-exposure-correction"), {"no-exposure-correction"});
            ::args::ValueFlag<std::string> ppisp_holdout_appearance(rendering_group, "ppisp_holdout_appearance", lfs::core::args::optimization_cli_help("--ppisp-holdout-appearance"), {"ppisp-holdout-appearance"});
            ::args::Flag use_ppisp(rendering_group, "ppisp", lfs::core::args::optimization_cli_help("--ppisp"), {"ppisp"});
            ::args::Flag no_ppisp_exif_exposure(rendering_group, "no_ppisp_exif_exposure", lfs::core::args::optimization_cli_help("--no-ppisp-exif-exposure"), {"no-ppisp-exif-exposure"});
            ::args::Flag ppisp_controller(rendering_group, "ppisp_controller", lfs::core::args::optimization_cli_help("--ppisp-controller"), {"ppisp-controller"});
            ::args::Flag ppisp_freeze_from_sidecar(rendering_group, "ppisp_freeze", lfs::core::args::optimization_cli_help("--ppisp-freeze"), {"ppisp-freeze"});
            ::args::ValueFlag<std::string> ppisp_sidecar_path(rendering_group, "path", "Path to PPISP sidecar (.ppisp) used for frozen PPISP training", {"ppisp-sidecar"});
            ::args::Flag gut(rendering_group, "gut", lfs::core::args::optimization_cli_help("--gut"), {"gut"});

            // =============================================================================
            // OUTPUT OPTIONS
            // =============================================================================
            ::args::Group output_sep(parser, " ");
            ::args::Group output_group(parser, "OUTPUT OPTIONS:");
            ::args::Flag enable_eval(output_group, "eval", lfs::core::args::optimization_cli_help("--eval"), {"eval"});
            ::args::Flag eval_all(output_group, "eval_all", lfs::core::args::optimization_cli_help("--eval-all"), {"eval-all"});
            ::args::Flag eval_flip(output_group, "eval_flip", lfs::core::args::optimization_cli_help("--eval-flip"), {"eval-flip"});
            ::args::Flag eval_green_infill(output_group, "eval_green_infill", lfs::core::args::optimization_cli_help("--eval-green-infill"), {"eval-green-infill"});
            ::args::MapFlag<std::string, lfs::core::param::EvalSpace> eval_space(
                output_group, "eval_space", lfs::core::args::optimization_cli_help("--eval-space"), {"eval-space"},
                EVAL_SPACES);
            ::args::MapFlag<std::string, lfs::core::param::EvalBitDepth> eval_bit_depth(
                output_group, "eval_bit_depth", lfs::core::args::optimization_cli_help("--eval-bit-depth"),
                {"eval-bit-depth"}, EVAL_BIT_DEPTHS);
            ::args::ValueFlag<std::string> eval_mask(output_group, "source", lfs::core::args::optimization_cli_help("--eval-mask"), {"eval-mask"});
            ::args::ValueFlag<float> eval_mask_opacity(output_group, "opacity", lfs::core::args::optimization_cli_help("--eval-mask-opacity"), {"eval-mask-opacity"});
            ::args::ValueFlag<std::string> eval_mask_report(output_group, "sets", std::string(EVAL_MASK_REPORT_HELP), {"eval-mask-report"});
            ::args::Flag no_download(output_group, "no_download", "Do not download optional model weights", {"no-download"});
            ::args::ValueFlagList<std::string> eval_steps(output_group, "eval_steps", "Evaluation iterations as a comma list, e.g. 1000,7000,30000 (replaces the default 7000,30000; the final iteration is always evaluated)", {"eval-steps"});
            ::args::Flag no_save_eval_images(output_group, "no_save_eval_images", "Disable saving of evaluation comparison images (GT vs rendered) during eval (default: enabled)", {"no-save-eval-images"});
            ::args::Flag keep_all_checkpoints(output_group, "enabled", lfs::core::args::optimization_cli_help("--keep-all-checkpoints"), {"keep-all-checkpoints"});
            ::args::Flag no_keep_all_checkpoints(output_group, "disabled", "Replace the checkpoint superseded by each new training save, preserving existing history. Overrides the saved project setting.", {"no-keep-all-checkpoints"});
            ::args::Flag session_colors(output_group, "session_colors", lfs::core::args::optimization_cli_help("--session-colors"), {"session-colors"});
            ::args::ValueFlagList<std::string> timelapse_images(output_group, "timelapse_images", "Image filenames to render timelapse images for", {"timelapse-images"});
            ::args::ValueFlag<int> timelapse_every(output_group, "timelapse_every", "Render timelapse image every N iterations (default: 50)", {"timelapse-every"});
            ::args::ValueFlagList<std::string> save_project_at_iteration(
                output_group, "iterations",
                "Save a .licht project through the training snapshot service at these iterations, as a comma list, e.g. 7000,30000",
                {"save-project-at-iter"});
            ::args::ValueFlag<std::string> save_project_path(
                output_group, "path",
                "Destination for --save-project-at-iter. If omitted, the bound project path is used. Required with "
                "several iterations: each is then a standalone <stem>_<iter>.licht with a new project ID and only "
                "that iteration's checkpoint. A run from a project keeps that project's other nodes and embedded "
                "dataset. An existing file fails the run before training",
                {"save-project-path"});

            // =============================================================================
            // UI OPTIONS
            // =============================================================================
            ::args::Group ui_sep(parser, " ");
            ::args::Group ui_group(parser, "UI OPTIONS:");
            ::args::Flag headless(ui_group, "headless", lfs::core::args::optimization_cli_help("--headless"), {"headless"});
            ::args::Flag auto_train(ui_group, "start", "Start training or SLAM reconstruction immediately on startup", {"train", "start"});
            ::args::Flag safe_mode(ui_group, "safe_mode", "Start with user plugins disabled (recovery mode)", {"safe-mode"});
            ::args::Flag reset_preferences(ui_group, "reset_preferences", "Back up and reset application preferences", {"reset-preferences"});
            ::args::Flag reset_layout(ui_group, "reset_layout", "Back up and reset the UI layout", {"reset-layout"});
            ::args::Flag reset_all_settings(ui_group, "reset_all_settings", "Back up and reset application preferences, UI layout, and window state", {"reset-all-settings"});
#ifndef LFS_BUILD_PORTABLE
            ::args::Flag no_splash(ui_group, "no_splash", "Skip splash screen on startup", {"no-splash"});
#endif
            ::args::Flag debug_python(ui_group, "debug_python", "Start debugpy listener on port 5678 for plugin debugging", {"debug-python"});
            ::args::ValueFlag<int> debug_python_port(ui_group, "port", "Port for debugpy listener (default: 5678)", {"debug-python-port"});
            ::args::ValueFlag<int> mcp_port(ui_group, "port", "Override the MCP server port for this GUI launch (not available in headless mode; does not change the saved preference)", {"mcp-port"});

            // =============================================================================
            // PERF / PROFILING
            // =============================================================================
            ::args::Group perf_sep(parser, " ");
            ::args::Group perf_group(parser, "PERF / PROFILING:");
            ::args::Flag perf_bench(perf_group, "perf_bench",
                                    "Enable in-process perf bench collector (writes output/perf_bench.json)",
                                    {"perf-bench"});
            ::args::ValueFlag<int> perf_bench_warmup(perf_group, "N",
                                                     "Warmup iterations excluded from steady-state metrics (default: 200)",
                                                     {"perf-bench-warmup"});
            ::args::ValueFlag<std::string> profile_window(perf_group, "START:STOP",
                                                          "cudaProfilerStart/Stop window [START, STOP); enables per-iter NVTX ranges",
                                                          {"profile-window"});

            ::args::Group portal(parser, "PORTAL TRAINING BOARD & TELEMETRY:");
            ::args::Flag portal_sync(portal, "sync", "Stream training telemetry to Portal", {"portal-sync"});
            PortalFlag portal_training(portal, "id-or-name", "Target training UUID or title (implies sync)", {"portal-training"});
            PortalFlag portal_training_id(portal, "uuid", "Resolved training UUID (implies sync)", {"portal-training-id"});
            PortalFlag portal_run_name(portal, "name", "Portal run name", {"portal-run-name"});
            ::args::MapFlag<std::string, std::string> portal_resume_mode(
                portal, "mode", "Checkpoint resume behavior", {"portal-resume-mode"},
                {{"auto", "auto"}, {"continue", "continue"}, {"fork", "fork"}}, "auto");

            // =============================================================================
            // LOGGING
            // =============================================================================
            ::args::Group logging_sep(parser, " ");
            ::args::Group logging_group(parser, "LOGGING:");
            ::args::ValueFlag<std::string> log_level(logging_group, "level", "Log level: trace, debug, info, perf, warn, error, critical, off (default: info)", {"log-level"});
            ::args::Flag verbose(logging_group, "verbose", "Verbose output (equivalent to --log-level debug)", {"verbose"});
            ::args::Flag quiet(logging_group, "quiet", "Suppress non-error output (equivalent to --log-level error)", {'q', "quiet"});
            ::args::ValueFlag<std::string> log_file(logging_group, "file", "Optional log file path", {"log-file"});
            ::args::ValueFlag<std::string> log_filter(logging_group, "pattern", "Filter log messages (glob: *foo*, regex: \\\\d+)", {"log-filter"});
            ::args::Flag tcp_connection(parser, "tcp_connection", "Use TCP connection for signals and events", {"tcp-connection"});
            ::args::ValueFlag<int> tcp_server_connection_port(parser, "tcp_server_connection_port", "TCP connection port when tcp connection is in use for server requests, -1 for auto", {"tcp-server-port"});
            ::args::ValueFlag<int> tcp_broadcast_connection_port(parser, "tcp_broadcast_connection_port", "TCP connection port when tcp connection is in use for broadcasting, -1 for auto", {"tcp-broadcast-port"});

            // =============================================================================
            // EXTENSIONS
            // =============================================================================
            ::args::Group extensions_sep(parser, " ");
            ::args::Group extensions_group(parser, "EXTENSIONS:");
            ::args::ValueFlagList<std::string> python_scripts(extensions_group, "path", "Python script(s) for custom training callbacks", {"python-script"});

            if (inspect) {
                inspect(parser);
                return std::make_tuple(ParseResult::Help, std::function<void()>{});
            }

            // Parse arguments
            try {
                parser.Prog(args.front());
                parser.ParseArgs(std::vector<std::string>(args.begin() + 1, args.end()));
            } catch (const ::args::Help&) {
                if (!validate_only) {
                    std::print("{}", parser.Help());
                }
                return std::make_tuple(ParseResult::Help, std::function<void()>{});
            } catch (const ::args::Completion& e) {
                if (!validate_only) {
                    std::print("{}", e.what());
                }
                return std::make_tuple(ParseResult::Help, std::function<void()>{});
            } catch (const ::args::ParseError& e) {
                if (validate_only) {
                    return std::unexpected(std::format("Parse error: {}", e.what()));
                }
                return std::unexpected(std::format("Parse error: {}\n{}", e.what(), parser.Help()));
            }

            const auto cli_option_present = [&args](const std::initializer_list<std::string_view> names) {
                for (size_t i = 1; i < args.size(); ++i) {
                    const std::string_view arg = args[i];
                    for (const std::string_view name : names) {
                        if (arg == name) {
                            return true;
                        }
                        if (name.starts_with("--") &&
                            arg.size() > name.size() &&
                            arg.starts_with(name) &&
                            arg[name.size()] == '=') {
                            return true;
                        }
                        const bool short_option_with_joined_value =
                            name.size() == 2 && name[1] != '-' &&
                            arg.size() > name.size() && arg.starts_with(name);
                        if (short_option_with_joined_value) {
                            return true;
                        }
                    }
                }
                return false;
            };

            if (keep_all_checkpoints && no_keep_all_checkpoints) {
                return std::unexpected("--keep-all-checkpoints and --no-keep-all-checkpoints are mutually exclusive");
            }
            if (export_sky_shell && no_export_sky_shell) {
                return std::unexpected("--export-sky-shell and --no-export-sky-shell are mutually exclusive");
            }

            if (cli_option_present({"-i", "--iter"}) && cli_option_present({"--steps-scaler"})) {
                return std::unexpected("--iter and --steps-scaler are mutually exclusive: --iter sets the iteration count exactly, --steps-scaler rescales the default schedule");
            }

            // Initialize logger (CLI args override environment variable)
            if (!validate_only) {
                auto level = lfs::core::LogLevel::Info;
                std::string log_file_path;
                std::string filter_pattern;

                // Check environment variable first
                if (const auto env_level = lfs::core::environment::value("LFS_LOG_LEVEL")) {
                    std::string error;
                    if (!parse_log_level(std::string(*env_level), level, error))
                        return std::unexpected(error);
                }
                // Verbose/quiet flags override environment variable
                if (verbose) {
                    level = lfs::core::LogLevel::Debug;
                }
                if (quiet) {
                    level = lfs::core::LogLevel::Error;
                }
                // CLI --log-level takes final precedence
                if (log_level) {
                    std::string error;
                    if (!parse_log_level(::args::get(log_level), level, error))
                        return std::unexpected(error);
                }
                if (log_file) {
                    log_file_path = ::args::get(log_file);
                }
                if (log_filter) {
                    filter_pattern = ::args::get(log_filter);
                }

                std::string default_log_root;
                if (const auto paths = lfs::core::UserPaths::resolve())
                    default_log_root = lfs::core::path_to_utf8(paths->logDir().parent_path());
                lfs::core::Logger::get().init(
                    level, log_file_path, filter_pattern, false, default_log_root);

                LOG_DEBUG("Logger initialized with level: {}", static_cast<int>(level));
                if (!filter_pattern.empty()) {
                    LOG_DEBUG("Log filter: {}", filter_pattern);
                }
                if (!log_file_path.empty()) {
                    LOG_DEBUG("Logging to file: {}", log_file_path);
                }
            } else {
                if (log_level) {
                    auto level = lfs::core::LogLevel::Info;
                    std::string error;
                    if (!parse_log_level(::args::get(log_level), level, error))
                        return std::unexpected(error);
                }
            }

            // Check if explicitly displaying help
            if (help) {
                return std::make_tuple(ParseResult::Help, std::function<void()>{});
            }

            // Validate --profile-window early (START:STOP integers, START < STOP).
            std::optional<int> parsed_profile_start;
            std::optional<int> parsed_profile_stop;
            if (profile_window) {
                const auto win = ::args::get(profile_window);
                const auto colon = win.find(':');
                if (colon == std::string::npos) {
                    return std::unexpected(
                        "--profile-window expects START:STOP (e.g. 200:500)");
                }
                try {
                    parsed_profile_start = std::stoi(win.substr(0, colon));
                    parsed_profile_stop = std::stoi(win.substr(colon + 1));
                } catch (const std::exception&) {
                    return std::unexpected(
                        "--profile-window expects integer START:STOP (e.g. 200:500)");
                }
                if (*parsed_profile_start < 0 || *parsed_profile_stop < 0 ||
                    *parsed_profile_stop <= *parsed_profile_start) {
                    return std::unexpected(
                        "--profile-window requires 0 <= START < STOP");
                }
            }

            params.include_provenance = !no_provenance;

            // NO ARGUMENTS = VIEWER MODE (empty)
            if (args.size() == 1) {
                return std::make_tuple(ParseResult::Success, std::function<void()>{});
            }

#ifdef LFS_BUILD_PORTABLE
            const bool per_launch_no_splash = false;
#else
            const bool per_launch_no_splash = bool(no_splash);
#endif
            const std::optional<int> per_launch_mcp_port =
                mcp_port ? std::optional<int>(::args::get(mcp_port)) : std::nullopt;
            if (per_launch_mcp_port && (headless || render_camera_path || slam_only)) {
                return std::unexpected(
                    "ERROR: --mcp-port is not supported in headless mode; enable the GUI");
            }

            constexpr std::string_view kSlamCalibrationCaptureError =
                "ERROR: --slam-calibration requires a SLAM capture --data-path";

            auto resolve_slam_calibration_arg = [&]() -> lfs::Result<std::filesystem::path> {
                const auto calib_path = absolute_input_path(::args::get(slam_calibration));
                if (!lfs::core::is_slam_calibration_json(calib_path)) {
                    return lfs::make_error(lfs::ErrorInit{
                        .code = lfs::ErrorCode::InvalidArgument,
                        .domain = lfs::ErrorDomain::Core,
                        .user_message = std::format(
                            "ERROR: --slam-calibration must be a camera or rig calibration JSON file: '{}'",
                            lfs::core::path_to_utf8(calib_path)),
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    });
                }
                return calib_path;
            };

            const bool camera_mask_given = cli_option_present({"--camera-mask"});
            std::vector<lfs::core::param::CameraMaskSpec> parsed_camera_masks;
            if (camera_mask_given) {
                for (const auto& raw_spec : ::args::get(camera_masks)) {
                    if (raw_spec == "none") {
                        parsed_camera_masks.clear();
                        continue;
                    }
                    auto parsed = lfs::core::param::parse_camera_mask_spec(raw_spec);
                    if (!parsed) {
                        return std::unexpected(std::format(
                            "ERROR: Invalid --camera-mask '{}'. Expected [CAMERA:]FILE or 'none'",
                            raw_spec));
                    }
                    parsed->file = absolute_input_path(lfs::core::path_to_utf8(parsed->file));
                    std::error_code ec;
                    if (!lfs::core::native_fs::exists(parsed->file, ec)) {
                        return std::unexpected(std::format(
                            "ERROR: Camera mask file does not exist: '{}'",
                            lfs::core::path_to_utf8(parsed->file)));
                    }
                    if (!lfs::core::native_fs::is_regular_file(parsed->file, ec)) {
                        return std::unexpected(std::format(
                            "ERROR: Camera mask path is not a regular file: '{}'",
                            lfs::core::path_to_utf8(parsed->file)));
                    }
                    try {
                        const auto [w, h, c] = lfs::core::get_image_info(parsed->file);
                        if (w < 1 || h < 1 || c < 1) {
                            return std::unexpected(std::format(
                                "ERROR: Camera mask file is not a readable image: '{}'",
                                lfs::core::path_to_utf8(parsed->file)));
                        }
                    } catch (const std::exception& e) {
                        return std::unexpected(std::format(
                            "ERROR: Camera mask file '{}' could not be read: {}",
                            lfs::core::path_to_utf8(parsed->file), e.what()));
                    }
                    parsed_camera_masks.push_back(std::move(*parsed));
                }
            }

            if (slam_only) {
                if (view_ply || render_camera_path || import_cameras || resume_checkpoint ||
                    temporal_training || init_path || tcp_connection) {
                    return std::unexpected(
                        "ERROR: --slam cannot be combined with --view, --render-camera-path, --import-cameras, --resume, --temporal, --init, or --tcp-connection");
                }
                const bool has_slam_data = data_path && !::args::get(data_path).empty();
                const bool has_slam_out = output_path && !::args::get(output_path).empty();
                if (!has_slam_data || !has_slam_out) {
                    return std::unexpected(std::format(
                        "ERROR: --slam requires both --data-path and --output-path to process poses and write COLMAP\n\n{}",
                        parser.Help()));
                }
                const auto resolved_capture =
                    lfs::core::resolve_slam_capture_path(absolute_input_path(::args::get(data_path)));
                if (!resolved_capture) {
                    return std::unexpected(std::format(
                        "ERROR: --slam requires a SLAM capture --data-path (.mp4, .mov, .insv, .osv, .mcap, .bag, capture directory, or image-sequence directory): '{}'",
                        ::args::get(data_path)));
                }
                params.slam_only = true;
                params.slam_capture_path = *resolved_capture;
                if (slam_fps) {
                    const double v = ::args::get(slam_fps);
                    if (!std::isfinite(v) || v < 1.0 || v > 60.0) {
                        return std::unexpected("ERROR: --slam-fps must be between 1 and 60");
                    }
                    params.slam_fps = v;
                }
                if (slam_no_dense) {
                    params.slam_no_dense = true;
                }
                if (slam_sky_mask && slam_no_sky_mask) {
                    return std::unexpected("ERROR: --slam-sky-mask and --slam-no-sky-mask cannot be used together");
                }
                if (slam_no_sky_mask) {
                    params.slam_ignore_sky = false;
                } else if (slam_sky_mask) {
                    params.slam_ignore_sky = true;
                }
                if (slam_deterministic) {
                    params.slam_deterministic = true;
                }
                if (slam_packed_fisheye) {
                    std::string layout = ::args::get(slam_packed_fisheye);
                    std::transform(layout.begin(), layout.end(), layout.begin(),
                                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                    std::replace(layout.begin(), layout.end(), '-', '_');
                    if (layout != "side_by_side" && layout != "top_bottom") {
                        return std::unexpected(
                            "ERROR: --slam-packed-fisheye must be 'side-by-side' or 'top-bottom'");
                    }
                    params.slam_packed_fisheye = std::move(layout);
                }
                if (slam_reverse_packed_lenses) {
                    if (params.slam_packed_fisheye.empty()) {
                        return std::unexpected(
                            "ERROR: --slam-reverse-packed-lenses requires --slam-packed-fisheye");
                    }
                    params.slam_reverse_packed_lenses = true;
                }
                if (slam_equirectangular) {
                    if (!params.slam_packed_fisheye.empty()) {
                        return std::unexpected(
                            "ERROR: --slam-packed-fisheye and --slam-equirectangular cannot be combined");
                    }
                    params.slam_equirectangular = true;
                }
                if (slam_color) {
                    params.slam_color = ::args::get(slam_color);
                    if (params.slam_color.empty())
                        return std::unexpected("ERROR: --slam-color requires a color conversion or .cube path");
                }
                if (slam_calibration) {
                    const auto calib_path = resolve_slam_calibration_arg();
                    if (!calib_path)
                        return std::unexpected(std::string(calib_path.error().user_message()));
                    params.slam_calibration = *calib_path;
                }
                if (slam_floorplan) {
                    params.slam_floorplan = lfs::core::utf8_to_path(::args::get(slam_floorplan));
                }
                if (slam_floorplan_res) {
                    const double r = ::args::get(slam_floorplan_res);
                    if (!std::isfinite(r) || r <= 0.0 || r > 10.0) {
                        return std::unexpected("ERROR: --slam-floorplan-resolution must be between 0 and 10");
                    }
                    params.slam_floorplan_resolution = r;
                }
                if (slam_sharp_spatial || slam_min_sharpness || slam_max_overlap || slam_max_frames || slam_export_fps) {
                    params.slam_frame_select = true;
                }
                if (slam_min_sharpness) {
                    const float v = ::args::get(slam_min_sharpness);
                    if (!std::isfinite(v) || v < 0.0f || v > 1.5f) {
                        return std::unexpected("ERROR: --slam-min-sharpness must be between 0.0 and 1.5");
                    }
                    params.slam_min_sharpness_ratio = v;
                    params.slam_sharp_only = (v > 0.0f);
                }
                if (slam_max_overlap) {
                    const float v = ::args::get(slam_max_overlap);
                    if (!std::isfinite(v) || v < 0.0f || v > 100.0f) {
                        return std::unexpected("ERROR: --slam-max-overlap must be between 0 and 100");
                    }
                    params.slam_max_overlap_pct = v;
                    params.slam_spatial_select = (v < 100.0f);
                }
                if (slam_max_frames) {
                    params.slam_max_frames = ::args::get(slam_max_frames);
                }
                if (slam_export_fps) {
                    const float v = ::args::get(slam_export_fps);
                    if (!std::isfinite(v) || (v != 0.0f && (v < 0.1f || v > 30.0f))) {
                        return std::unexpected("ERROR: --slam-export-fps must be 0 (auto) or between 0.1 and 30");
                    }
                    params.slam_export_fps = v;
                }
                params.dataset.output_path = lfs::core::utf8_to_path(::args::get(output_path));
                params.dataset.output_path_explicit = true;
                if (create_output_directory && !validate_only) {
                    if (auto error = ensure_training_output_directory(params.dataset.output_path))
                        return std::unexpected(*error);
                }
                params.dataset.camera_masks = parsed_camera_masks;
                return std::make_tuple(
                    ParseResult::Success,
                    std::function<void()>([&params, parsed_camera_masks]() {
                        params.optimization.headless = true;
                        params.dataset.camera_masks = parsed_camera_masks;
                    }));
            }

            // Viewer mode: one or more files or directories. Bare positional paths and
            // space-separated paths after -v/--view are rewritten to repeated -v in
            // parse_args_and_params so they share this branch.
            if (view_ply) {
                if (slam_calibration) {
                    return std::unexpected(std::string(kSlamCalibrationCaptureError));
                }
                for (const auto& view_path_str : ::args::get(view_ply)) {
                    if (!view_path_str.empty()) {
                        const auto applied = apply_view_path(params, view_path_str);
                        if (!applied)
                            return std::unexpected(applied.error());
                    }
                }

                if (gut) {
                    params.optimization.gut = true;
                }
                if (!valid_mcp_port(per_launch_mcp_port)) {
                    return std::unexpected(kMcpPortRangeError);
                }
                apply_per_launch_ui_flags(params, per_launch_no_splash, per_launch_mcp_port);
                // parse_args_and_params replaces optimization with defaults
                // after this return; re-apply so --no-splash survives.
                return std::make_tuple(
                    ParseResult::Success,
                    std::function<void()>([&params, per_launch_no_splash,
                                           per_launch_mcp_port]() {
                        apply_per_launch_ui_flags(
                            params, per_launch_no_splash, per_launch_mcp_port);
                    }));
            }

            // Headless camera-path -> video render mode: no training, no window.
            if (render_camera_path) {
                if (slam_calibration) {
                    return std::unexpected(std::string(kSlamCalibrationCaptureError));
                }
                const auto& camera_path_str = ::args::get(render_camera_path);
                const auto camera_path = lfs::core::utf8_to_path(camera_path_str);
                if (!lfs::core::native_fs::exists(camera_path)) {
                    return std::unexpected(std::format("Camera path file does not exist: {}", camera_path_str));
                }
                if (!render_load || ::args::get(render_load).empty()) {
                    return std::unexpected(std::format(
                        "ERROR: --render-camera-path requires --render-load\n\n{}", parser.Help()));
                }
                if (!render_output || ::args::get(render_output).empty()) {
                    return std::unexpected(std::format(
                        "ERROR: --render-camera-path requires --render-output\n\n{}", parser.Help()));
                }
                const auto load_path = lfs::core::utf8_to_path(::args::get(render_load));
                if (!lfs::core::native_fs::exists(load_path)) {
                    return std::unexpected(std::format("Scene to render does not exist: {}", ::args::get(render_load)));
                }

                lfs::core::param::RenderPathConfig cfg;
                cfg.camera_path = camera_path;
                cfg.load_path = load_path;
                cfg.output_path = lfs::core::utf8_to_path(::args::get(render_output));
                if (render_width) {
                    cfg.width = ::args::get(render_width);
                }
                if (render_height) {
                    cfg.height = ::args::get(render_height);
                }
                if (render_fps) {
                    cfg.fps = ::args::get(render_fps);
                }
                if (render_crf) {
                    cfg.crf = ::args::get(render_crf);
                }
                cfg.include_provenance = params.include_provenance;
                params.render_path = cfg;

                return std::make_tuple(ParseResult::Success, std::function<void()>{});
            }

            if (import_cameras && resume_checkpoint) {
                return std::unexpected("--import-cameras cannot be used together with --resume");
            }

            // Import COLMAP cameras only (no images required)
            if (import_cameras) {
                if (slam_calibration) {
                    return std::unexpected(std::string(kSlamCalibrationCaptureError));
                }
                const auto& import_path_str = ::args::get(import_cameras);
                if (!import_path_str.empty()) {
                    const std::filesystem::path import_path = lfs::core::utf8_to_path(import_path_str);
                    if (!lfs::core::native_fs::exists(import_path)) {
                        return std::unexpected(std::format("Path does not exist: {}", lfs::core::path_to_utf8(import_path)));
                    }
                    if (!lfs::core::native_fs::is_directory(import_path)) {
                        return std::unexpected(std::format("Expected directory for --import-cameras: {}", lfs::core::path_to_utf8(import_path)));
                    }
                    params.import_cameras_path = import_path;
                }
                return std::make_tuple(ParseResult::Success, std::function<void()>{});
            }

            // Check for resume mode
            if (resume_checkpoint) {
                const auto ckpt_path_str = ::args::get(resume_checkpoint);
                if (!ckpt_path_str.empty()) {
                    const auto ckpt_path = lfs::core::utf8_to_path(ckpt_path_str);
                    if (!lfs::core::native_fs::exists(ckpt_path)) {
                        return std::unexpected(std::format("Checkpoint file does not exist: {}", ckpt_path_str));
                    }
                    auto extension = lfs::core::path_to_utf8(ckpt_path.extension());
                    std::ranges::transform(
                        extension, extension.begin(),
                        [](const unsigned char character) {
                            return static_cast<char>(
                                std::tolower(character));
                        });
                    if (extension == ".licht") {
                        if (!lfs::io::project::isPublishedLichtPath(
                                ckpt_path)) {
                            return std::unexpected(
                                lfs::io::project::
                                    unpublishedLichtUserMessage(
                                        ckpt_path));
                        }
                        params.resume_project = ckpt_path;
                    } else {
                        params.resume_checkpoint = ckpt_path;
                    }
                }
            }
            if (init_path) {
                if (params.resume_checkpoint || params.resume_project) {
                    return std::unexpected("--init cannot be used together with --resume");
                }

                if (random) {
                    return std::unexpected("--init cannot be used together with --random");
                }

                const auto path_str = ::args::get(init_path);
                params.init_path = lfs::core::path_to_utf8(absolute_input_path(path_str));

                if (!lfs::core::native_fs::exists(lfs::core::utf8_to_path(path_str))) {
                    return std::unexpected(std::format("Initialization file does not exist: {}", path_str));
                }
            }

            if (cropbox) {
                const auto box = lfs::core::param::parse_eval_mask_box("bbox:" + ::args::get(cropbox));
                if (!box)
                    return std::unexpected(std::format(
                        "Invalid --cropbox '{}'. A box needs six numbers x0,y0,z0,x1,y1,z1 with each minimum below its maximum",
                        ::args::get(cropbox)));
                params.cropbox = *box;
            }
            if (cropbox_rotation) {
                if (!params.cropbox)
                    return std::unexpected("--cropbox-rotation turns the --cropbox box about its centre: it needs --cropbox");
                const auto rotation = lfs::core::param::parse_cropbox_rotation(::args::get(cropbox_rotation));
                if (!rotation)
                    return std::unexpected(std::format(
                        "Invalid --cropbox-rotation '{}'. A rotation needs three finite numbers rx,ry,rz in degrees",
                        ::args::get(cropbox_rotation)));
                params.cropbox_rotation = *rotation;
            }
            if (crop && !params.cropbox && !params.resume_checkpoint && !params.resume_project)
                return std::unexpected(
                    "--crop removes the splats outside the training crop box when training completes and when exporting: "
                    "it needs --cropbox, or a resumed project that has a crop box");

            auto add_splat_freeze = parse_add_splat_freeze_modifiers(args);
            if (!add_splat_freeze) {
                return std::unexpected(add_splat_freeze.error());
            }
            if (add_splats) {
                const auto add_splat_values = ::args::get(add_splats);
                if (add_splat_freeze->size() != add_splat_values.size()) {
                    return std::unexpected("--add-splat parser metadata is inconsistent");
                }
                for (size_t i = 0; i < add_splat_values.size(); ++i) {
                    const auto& path_str = add_splat_values[i];
                    const auto splat_path = absolute_input_path(path_str);
                    if (!lfs::core::native_fs::exists(splat_path)) {
                        return std::unexpected(std::format("Added splat does not exist: {}", path_str));
                    }
                    params.add_splat_paths.push_back(splat_path);
                    params.add_splat_freeze.push_back((*add_splat_freeze)[i]);
                }
            }

            if (noise_infill_mesh) {
                const auto& path_str = ::args::get(noise_infill_mesh);
                if (!lfs::core::native_fs::exists(absolute_input_path(path_str))) {
                    return std::unexpected(std::format("Noise infill mesh does not exist: {}", path_str));
                }
            }

            params.portal_sync = portal_sync || portal_training || portal_training_id;
            params.portal_training = *portal_training;
            params.portal_training_id = *portal_training_id;
            params.portal_run_name = *portal_run_name;
            params.portal_resume_mode = *portal_resume_mode;

            if (!sog_flags.read(params))
                return std::unexpected("Invalid SSOG LOD options");
            if (export_formats) {
                auto formats = parseFormatList(::args::get(export_formats));
                if (!formats) {
                    return std::unexpected(formats.error());
                }
                params.export_formats = std::move(*formats);
            }

            // Training mode
            const bool has_data_path = data_path && !::args::get(data_path).empty();
            const bool has_output_path = output_path && !::args::get(output_path).empty();
            const bool has_resume =
                params.resume_checkpoint.has_value() ||
                params.resume_project.has_value();

            const bool has_scripts = python_scripts && !::args::get(python_scripts).empty();
            // Headless scripts can run without a training source. TCP still needs one.
            // (--resume accepts both .resume checkpoints and .licht projects).
            if (headless && !has_data_path && !has_resume && (!has_scripts || tcp_connection || init_path)) {
                return std::unexpected(std::format(
                    "ERROR: Headless mode requires --data-path or --resume "
                    "(--resume file.licht counts as a project source)\n\n{}",
                    parser.Help()));
            }

            if (tcp_connection && !headless) {
                return std::unexpected(std::format(
                    "ERROR: TCP connection mode requires --headless\n\n{}",
                    parser.Help()));
            }

            // An untrained .licht on --data-path is a dataset source and, unless
            // --output-path redirects the result, also the project the run trains into.
            const auto data_path_value = has_data_path
                                             ? lfs::core::utf8_to_path(::args::get(data_path))
                                             : std::filesystem::path{};
            auto data_extension = lfs::core::path_to_utf8(data_path_value.extension());
            std::ranges::transform(
                data_extension, data_extension.begin(),
                [](const unsigned char character) {
                    return static_cast<char>(std::tolower(character));
                });
            const bool data_path_is_project = data_extension == ".licht";
            if (temporal_training) {
                if (!headless || !has_data_path || !has_output_path || data_extension != ".json" ||
                    has_resume || init_path)
                    return std::unexpected("--temporal requires --headless, a JSON --data-path and --output-path for a fresh training run");
                params.temporal_training = true;
            }
            const auto resolved_slam_capture =
                (has_data_path && !data_path_is_project && !has_resume && !temporal_training)
                    ? lfs::core::resolve_slam_capture_path(absolute_input_path(::args::get(data_path)))
                    : std::nullopt;

            if (slam_calibration && !resolved_slam_capture) {
                return std::unexpected(std::string(kSlamCalibrationCaptureError));
            }

            // Training mode requires both data-path and output-path.
            // Exceptions: a .licht carries its own destination, a SLAM capture
            // opens directly in Camera Tracking (or exports to -o when given),
            // and resume mode can work without explicit paths (extracted from checkpoint).
            if (resolved_slam_capture) {
                params.slam_capture_path = *resolved_slam_capture;
                if (slam_calibration) {
                    const auto calib_path = resolve_slam_calibration_arg();
                    if (!calib_path)
                        return std::unexpected(std::string(calib_path.error().user_message()));
                    params.slam_calibration = *calib_path;
                }
                if (has_output_path) {
                    params.dataset.output_path = lfs::core::utf8_to_path(::args::get(output_path));
                    if (create_output_directory && !validate_only) {
                        std::error_code ec;
                        lfs::core::native_fs::create_directories(params.dataset.output_path, ec);
                        if (ec) {
                            return std::unexpected(std::format(
                                "Failed to create output directory '{}': {}",
                                lfs::core::path_to_utf8(params.dataset.output_path), ec.message()));
                        }
                    }
                }
            } else if (has_data_path && (has_output_path || data_path_is_project)) {
                if (data_path_is_project) {
                    if (!lfs::io::project::isPublishedLichtPath(data_path_value)) {
                        return std::unexpected(
                            lfs::io::project::unpublishedLichtUserMessage(data_path_value));
                    }
                    params.dataset_project = data_path_value;
                } else {
                    params.dataset.data_path = absolute_input_path(::args::get(data_path));
                }
            } else if (has_data_path != has_output_path && !has_resume) {
                // Only require both if not in resume mode
                return std::unexpected(std::format(
                    "ERROR: Training mode requires both --data-path and --output-path\n\n{}",
                    parser.Help()));
            } else if (has_resume) {
                // Resume mode: paths are optional (will be read from checkpoint)
                if (has_data_path) {
                    params.dataset.data_path = absolute_input_path(::args::get(data_path));
                }
            }
            if (has_output_path) {
                params.dataset.output_path = lfs::core::utf8_to_path(::args::get(output_path));
                if (create_output_directory && !validate_only && !params.temporal_training) {
                    if (auto error = ensure_training_output_directory(params.dataset.output_path))
                        return std::unexpected(*error);
                }
            }

            if (strategy) {
                const auto strat = ::args::get(strategy);
                if (VALID_STRATEGIES.find(strat) == VALID_STRATEGIES.end()) {
                    return std::unexpected(std::format(
                        "ERROR: Invalid optimization strategy '{}'. Valid strategies are: mcmc, mrnf, igs+ (legacy aliases: mnrf, lfs)",
                        strat));
                }

                // Unlike other parameters that will be set later as overrides,
                // strategy must be set immediately to ensure correct JSON loading
                // in `read_optim_params_from_json()`
                params.optimization.strategy = std::string(lfs::core::param::canonical_strategy_name(strat));
            }

            if (training_profile) {
                const auto prof = ::args::get(training_profile);
                if (!lfs::core::param::is_valid_training_profile_name(prof)) {
                    return std::unexpected(std::format(
                        "ERROR: Invalid training profile '{}'. Valid profiles are: sfm, lidar (aliases: default, standard, lidar-flat, tersus)",
                        prof));
                }
            }

            if (training_schedule) {
                const auto schedule = ::args::get(training_schedule);
                const auto canonical = lfs::core::param::canonical_training_schedule_name(schedule);
                if (schedule.empty() || canonical.empty()) {
                    return std::unexpected(std::format(
                        "ERROR: Invalid training schedule '{}'. Valid schedules are: 'fast', 'linear' (aliases: auto, default, classic)",
                        schedule));
                }
                if (canonical == lfs::core::param::kTrainingScheduleFast &&
                    cli_option_present({"-i", "--iter", "--steps-scaler"})) {
                    return std::unexpected("--schedule fast cannot be combined with --iter or --steps-scaler; "
                                           "use --schedule linear or omit --schedule");
                }
            }

            if (config_file) {
                params.optimization.config_file = ::args::get(config_file);
                if (!strategy) {
                    params.optimization.strategy = ""; // Clear strategy to avoid using default strategy for evaluation of conflict
                }
            }

            if (max_width) {
                int width = ::args::get(max_width);
                if (width < 0) {
                    return std::unexpected("ERROR: --max-width must be 0 or greater");
                }
            }
            if (min_track_length) {
                int min_track = ::args::get(min_track_length);
                if (min_track < 0) {
                    return std::unexpected("ERROR: --min-track-length must be 0 or greater");
                }
            }
            if (dataloader_seed) {
                int seed = ::args::get(dataloader_seed);
                if (seed < 0) {
                    return std::unexpected("ERROR: --seed must be 0 or greater");
                }
            }
            if (!valid_mcp_port(per_launch_mcp_port)) {
                return std::unexpected(kMcpPortRangeError);
            }
            apply_per_launch_ui_flags(params, per_launch_no_splash, per_launch_mcp_port);

            // Validate sh_degree (0-3)
            if (sh_degree) {
                int degree = ::args::get(sh_degree);
                if (degree < 0 || degree > 3) {
                    return std::unexpected("ERROR: --sh-degree must be 0, 1, 2, or 3");
                }
            }

            if (ppisp_holdout_appearance &&
                !lfs::core::param::ppisp_holdout_appearance_from_string(::args::get(ppisp_holdout_appearance)))
                return std::unexpected("ERROR: --ppisp-holdout-appearance must be mean or nearest");

            if (morton_reorder_interval) {
                const int interval = ::args::get(morton_reorder_interval);
                if (interval < 0) {
                    return std::unexpected("ERROR: --morton-reorder-interval must be >= 0 (0 disables)");
                }
            }
            if (color_variance_warmup_iters && ::args::get(color_variance_warmup_iters) < 0)
                return std::unexpected("ERROR: --color-variance-warmup-iters must be >= 0");

            // Validate min_opacity (0.0-1.0)
            if (min_opacity) {
                float opacity = ::args::get(min_opacity);
                if (opacity < 0.0f || opacity > 1.0f) {
                    return std::unexpected("ERROR: --min-opacity must be between 0.0 and 1.0");
                }
            }

            // Validate init_num_pts (> 0)
            if (init_num_pts) {
                int pts = ::args::get(init_num_pts);
                if (pts <= 0) {
                    return std::unexpected("ERROR: --init-num-pts must be greater than 0");
                }
            }

            std::optional<lfs::core::param::BackgroundMode> parsed_bg_mode;
            if (bg_mode) {
                parsed_bg_mode = parse_bg_mode(::args::get(bg_mode));
                if (!parsed_bg_mode) {
                    return std::unexpected("ERROR: --bg-mode must be one of solidcolor, modulation, image, random, skysphere, or equirectangular");
                }
            }

            std::optional<std::array<float, 3>> parsed_bg_color;
            if (bg_color) {
                parsed_bg_color = parse_bg_color(::args::get(bg_color));
                if (!parsed_bg_color) {
                    return std::unexpected("ERROR: --bg-color must be #RRGGBB or (R,G,B) with 0-255 channels");
                }
            }

            if ((parsed_bg_mode == lfs::core::param::BackgroundMode::Image ||
                 parsed_bg_mode == lfs::core::param::BackgroundMode::Equirectangular) &&
                (!bg_image_path || ::args::get(bg_image_path).empty())) {
                return std::unexpected("ERROR: --bg-image-path is required when --bg-mode is image or equirectangular");
            }

            std::optional<std::vector<size_t>> eval_steps_val;
            if (cli_option_present({"--eval-steps"})) {
                auto steps = parse_iteration_list(::args::get(eval_steps), "--eval-steps");
                if (!steps)
                    return std::unexpected(std::string(steps.error().user_message()));
                eval_steps_val = std::move(*steps);
            }

            std::vector<size_t> save_project_at_iteration_val;
            if (cli_option_present({"--save-project-at-iter"})) {
                auto steps = parse_iteration_list(::args::get(save_project_at_iteration), "--save-project-at-iter");
                if (!steps)
                    return std::unexpected(std::string(steps.error().user_message()));
                save_project_at_iteration_val = std::move(*steps);
            }

            std::optional<std::string> eval_mask_val;
            if (cli_option_present({"--eval-mask"})) {
                auto parsed = parse_eval_mask(::args::get(eval_mask));
                if (!parsed)
                    return std::unexpected(std::string(parsed.error().user_message()));
                eval_mask_val = std::move(*parsed);
            }

            std::optional<std::string> eval_mask_report_val;
            if (cli_option_present({"--eval-mask-report"})) {
                auto parsed = parse_eval_mask_report(::args::get(eval_mask_report));
                if (!parsed)
                    return std::unexpected(std::string(parsed.error().user_message()));
                eval_mask_report_val = std::move(*parsed);
            }

            std::optional<lfs::core::param::NormalLossSpace> parsed_normal_loss_space;
            if (cli_option_present({"--normal-loss-space"})) {
                const auto value = ::args::get(normal_loss_space);
                parsed_normal_loss_space = lfs::core::param::normal_loss_space_from_string(value);
                if (!parsed_normal_loss_space) {
                    return std::unexpected(
                        "ERROR: --normal-loss-space must be one of auto, camera-opencv, camera-opengl, or world");
                }
            }

            // Create lambda to apply command line overrides after JSON loading
            auto apply_cmd_overrides = [&params,
                                        // Capture values, not references
                                        iterations_val = cli_option_present({"-i", "--iter"}) ? std::optional<uint32_t>(::args::get(iterations)) : std::optional<uint32_t>(),
                                        resize_factor_val = resize_factor ? std::optional<int>(::args::get(resize_factor)) : std::optional<int>(1), // default 1
                                        resize_factor_explicit = static_cast<bool>(resize_factor),
                                        max_width_val = max_width ? std::optional<int>(::args::get(max_width)) : std::optional<int>(3840),
                                        max_width_explicit = static_cast<bool>(max_width),
                                        min_track_length_val = cli_option_present({"--min-track-length"}) ? std::optional<int>(::args::get(min_track_length)) : std::optional<int>(),
                                        dataloader_seed_val = cli_option_present({"--seed"}) ? std::optional<int>(::args::get(dataloader_seed)) : std::optional<int>(),
                                        no_cpu_cache_flag = static_cast<bool>(no_cpu_cache),
                                        use_16bit_flag = static_cast<bool>(use_16bit),
                                        sharpen_kernel_val = cli_option_present({"--sharpen-kernel"}) ? std::optional<lfs::core::SharpenKernel>(::args::get(sharpen_kernel)) : std::optional<lfs::core::SharpenKernel>(),
                                        sharpen_amount_val = cli_option_present({"--sharpen-amount"}) ? std::optional<float>(::args::get(sharpen_amount)) : std::optional<float>(),
                                        sharpen_radius_val = cli_option_present({"--sharpen-radius"}) ? std::optional<float>(::args::get(sharpen_radius)) : std::optional<float>(),
                                        input_lut_val = cli_option_present({"--input-lut"}) ? std::optional<std::string>(input_lut_setting(::args::get(input_lut))) : std::optional<std::string>(),
                                        sharpen_threshold_val = cli_option_present({"--sharpen-threshold"}) ? std::optional<float>(::args::get(sharpen_threshold)) : std::optional<float>(),
                                        tcp_server_connection_port_val = tcp_server_connection_port ? std::optional<int>(::args::get(tcp_server_connection_port)) : std::optional<int>(),
                                        tcp_broadcast_connection_port_val = tcp_broadcast_connection_port ? std::optional<int>(::args::get(tcp_broadcast_connection_port)) : std::optional<int>(),
                                        tcp_connection_flag = bool(tcp_connection),
                                        max_cap_val = cli_option_present({"--max-cap"}) ? std::optional<int>(::args::get(max_cap)) : std::optional<int>(),
                                        config_file_val = cli_option_present({"--config"}) ? std::optional<std::string>(::args::get(config_file)) : std::optional<std::string>(),
                                        images_folder_val = cli_option_present({"--images"}) ? std::optional<std::string>(::args::get(images_folder)) : std::optional<std::string>(),
                                        test_every_val = cli_option_present({"--test-every"}) ? std::optional<int>(::args::get(test_every)) : std::optional<int>(),
                                        thin_structure_weight_val = cli_option_present({"--thin-structure-weight"}) ? std::optional<float>(::args::get(thin_structure_weight)) : std::optional<float>(),
                                        late_lr_anneal_val = cli_option_present({"--late-lr-anneal"}) ? std::optional<float>(::args::get(late_lr_anneal)) : std::optional<float>(),
                                        gradient_loss_weight_val = cli_option_present({"--gradient-loss-weight"}) ? std::optional<float>(::args::get(gradient_loss_weight)) : std::optional<float>(),
                                        densify_structure_weight_val = cli_option_present({"--densify-structure-weight"}) ? std::optional<float>(::args::get(densify_structure_weight)) : std::optional<float>(),
                                        color_variance_weight_val = cli_option_present({"--color-variance-weight"}) ? std::optional<float>(::args::get(color_variance_weight)) : std::optional<float>(),
                                        color_variance_warmup_iters_val = cli_option_present({"--color-variance-warmup-iters"}) ? std::optional<int>(::args::get(color_variance_warmup_iters)) : std::optional<int>(),
                                        steps_scaler_val = cli_option_present({"--steps-scaler"}) ? std::optional<float>(::args::get(steps_scaler)) : std::optional<float>(),
                                        sh_degree_interval_val = cli_option_present({"--sh-degree-interval"}) ? std::optional<int>(::args::get(sh_degree_interval)) : std::optional<int>(),
                                        morton_reorder_interval_val = cli_option_present({"--morton-reorder-interval"}) ? std::optional<int>(::args::get(morton_reorder_interval)) : std::optional<int>(),
                                        sh_degree_val = cli_option_present({"--sh-degree"}) ? std::optional<int>(::args::get(sh_degree)) : std::optional<int>(),
                                        min_opacity_val = cli_option_present({"--min-opacity"}) ? std::optional<float>(::args::get(min_opacity)) : std::optional<float>(),
                                        eval_mask_opacity_val = cli_option_present({"--eval-mask-opacity"}) ? std::optional<float>(::args::get(eval_mask_opacity)) : std::optional<float>(),
                                        cropbox_lr_scale_val = cli_option_present({"--cropbox-lr-scale"}) ? std::optional<float>(::args::get(cropbox_lr_scale)) : std::optional<float>(),
                                        cropbox_loss_weight_val = cli_option_present({"--cropbox-loss-weight"}) ? std::optional<float>(::args::get(cropbox_loss_weight)) : std::optional<float>(),
                                        cropbox_growth_inside_val = cli_option_present({"--cropbox-growth-inside"}) ? std::optional<float>(::args::get(cropbox_growth_inside)) : std::optional<float>(),
                                        init_num_pts_val = cli_option_present({"--init-num-pts"}) ? std::optional<int>(::args::get(init_num_pts)) : std::optional<int>(),
                                        init_extent_val = cli_option_present({"--init-extent"}) ? std::optional<float>(::args::get(init_extent)) : std::optional<float>(),
                                        init_mesh_resolution_val = cli_option_present({"--init-mesh-resolution"}) ? std::optional<int>(::args::get(init_mesh_resolution)) : std::optional<int>(),
                                        noise_infill_mesh_val = cli_option_present({"--noise-infill-mesh"}) ? std::optional<std::string>(lfs::core::path_to_utf8(absolute_input_path(::args::get(noise_infill_mesh)))) : std::optional<std::string>(),
                                        strategy_val = cli_option_present({"--strategy"}) ? std::optional<std::string>(::args::get(strategy)) : std::optional<std::string>(),
                                        timelapse_images_val = cli_option_present({"--timelapse-images"}) ? std::optional<std::vector<std::string>>(::args::get(timelapse_images)) : std::optional<std::vector<std::string>>(),
                                        timelapse_every_val = cli_option_present({"--timelapse-every"}) ? std::optional<int>(::args::get(timelapse_every)) : std::optional<int>(),
                                        // Sparsity parameters
                                        popspa_target_count_val = cli_option_present({"--popspa-target-count"}) ? std::optional<int>(::args::get(popspa_target_count)) : std::optional<int>(),
                                        // Perf / profiling
                                        perf_bench_flag = bool(perf_bench),
                                        perf_bench_warmup_val = cli_option_present({"--perf-bench-warmup"}) ? std::optional<int>(::args::get(perf_bench_warmup)) : std::optional<int>(),
                                        profile_start_val = parsed_profile_start,
                                        profile_stop_val = parsed_profile_stop,
                                        // Mask parameters
                                        mask_mode_val = cli_option_present({"--mask-mode"}) ? std::optional<lfs::core::param::MaskMode>(::args::get(mask_mode)) : std::optional<lfs::core::param::MaskMode>(),
                                        camera_mask_given,
                                        camera_masks_val = parsed_camera_masks,
                                        depth_loss_weight_val = cli_option_present({"--depth-loss-weight"}) ? std::optional<float>(::args::get(depth_loss_weight)) : std::optional<float>(),
                                        depth_loss_mode_val = cli_option_present({"--depth-loss-mode"}) ? std::optional<std::string>(::args::get(depth_loss_mode)) : std::optional<std::string>(),
                                        surface_depth_flag = bool(surface_depth),
                                        no_surface_depth_flag = bool(no_surface_depth),
                                        lidar_depth_weight_val = cli_option_present({"--lidar-depth-weight"}) ? std::optional<float>(::args::get(lidar_depth_weight)) : std::optional<float>(),
                                        lidar_depth_late_floor_val = cli_option_present({"--lidar-depth-late-floor"}) ? std::optional<float>(::args::get(lidar_depth_late_floor)) : std::optional<float>(),
                                        normal_loss_weight_val = cli_option_present({"--normal-loss-weight"}) ? std::optional<float>(::args::get(normal_loss_weight)) : std::optional<float>(),
                                        normal_prior_depth_weight_val = cli_option_present({"--normal-prior-depth-weight"}) ? std::optional<float>(::args::get(normal_prior_depth_weight)) : std::optional<float>(),
                                        normal_consistency_weight_val = cli_option_present({"--normal-consistency-weight"}) ? std::optional<float>(::args::get(normal_consistency_weight)) : std::optional<float>(),
                                        normal_flatten_weight_val = cli_option_present({"--normal-flatten-weight"}) ? std::optional<float>(::args::get(normal_flatten_weight)) : std::optional<float>(),
                                        normal_start_fraction_val = cli_option_present({"--normal-start-fraction"}) ? std::optional<float>(::args::get(normal_start_fraction)) : std::optional<float>(),
                                        normal_end_fraction_val = cli_option_present({"--normal-end-fraction"}) ? std::optional<float>(::args::get(normal_end_fraction)) : std::optional<float>(),
                                        ppisp_holdout_appearance_val = cli_option_present({"--ppisp-holdout-appearance"}) ? std::optional<std::string>(::args::get(ppisp_holdout_appearance)) : std::optional<std::string>(),
                                        normal_loss_space_val = parsed_normal_loss_space,
                                        training_profile_val = cli_option_present({"--profile", "--training-profile"}) ? std::optional<std::string>(::args::get(training_profile)) : std::optional<std::string>(),
                                        training_schedule_val = cli_option_present({"--schedule", "--training-schedule"}) ? std::optional<std::string>(::args::get(training_schedule)) : std::optional<std::string>(),
                                        flat_init_flag = bool(flat_init),
                                        flat_init_ratio_val = cli_option_present({"--flat-init-ratio"}) ? std::optional<float>(::args::get(flat_init_ratio)) : std::optional<float>(),
                                        flat_init_tangent_scale_val = cli_option_present({"--flat-init-tangent-scale"}) ? std::optional<float>(::args::get(flat_init_tangent_scale)) : std::optional<float>(),
                                        max_flatness_ratio_val = cli_option_present({"--max-flatness-ratio"}) ? std::optional<float>(::args::get(max_flatness_ratio)) : std::optional<float>(),
                                        max_elongation_ratio_val = cli_option_present({"--max-elongation-ratio"}) ? std::optional<float>(::args::get(max_elongation_ratio)) : std::optional<float>(),
                                        use_lidar_priors_flag = bool(use_lidar_priors),
                                        // Python scripts
                                        python_scripts_val = cli_option_present({"--python-script"}) ? std::optional<std::vector<std::string>>(::args::get(python_scripts)) : std::optional<std::vector<std::string>>(),
                                        centralize_val = cli_option_present({"--centralize"}) ? std::optional<std::string>(::args::get(centralize)) : std::optional<std::string>(),
                                        // Capture flag states
                                        enable_mip_flag = bool(enable_mip),
                                        use_bilateral_grid_flag = bool(use_bilateral_grid),
                                        use_exposure_correction_flag = bool(use_exposure_correction),
                                        no_exposure_correction_flag = bool(no_exposure_correction),
                                        opacity_decay_rendered_only_flag = bool(opacity_decay_rendered_only),
                                        crop_flag = bool(crop),
                                        no_opacity_decay_rendered_only_flag = bool(no_opacity_decay_rendered_only),
                                        pose_opt_flag = bool(pose_opt),
                                        no_calibration_correction_flag = bool(no_calibration_correction),
                                        use_ppisp_flag = bool(use_ppisp),
                                        no_ppisp_exif_exposure_flag = bool(no_ppisp_exif_exposure),
                                        ppisp_controller_flag = bool(ppisp_controller),
                                        ppisp_freeze_from_sidecar_flag = bool(ppisp_freeze_from_sidecar),
                                        ppisp_sidecar_path_val = cli_option_present({"--ppisp-sidecar"}) ? std::optional<std::string>(::args::get(ppisp_sidecar_path)) : std::optional<std::string>(),
                                        enable_eval_flag = bool(enable_eval),
                                        eval_all_flag = bool(eval_all),
                                        eval_flip_flag = bool(eval_flip),
                                        eval_green_infill_flag = bool(eval_green_infill),
                                        eval_space_val = cli_option_present({"--eval-space"}) ? std::optional<lfs::core::param::EvalSpace>(::args::get(eval_space)) : std::optional<lfs::core::param::EvalSpace>(),
                                        eval_bit_depth_val = cli_option_present({"--eval-bit-depth"}) ? std::optional<lfs::core::param::EvalBitDepth>(::args::get(eval_bit_depth)) : std::optional<lfs::core::param::EvalBitDepth>(),
                                        eval_mask_val = std::move(eval_mask_val),
                                        eval_mask_report_val = std::move(eval_mask_report_val),
                                        no_download_flag = bool(no_download),
                                        headless_flag = bool(headless),
                                        auto_train_flag = bool(auto_train),
                                        safe_mode_flag = bool(safe_mode),
                                        reset_preferences_flag = bool(reset_preferences),
                                        reset_layout_flag = bool(reset_layout),
                                        reset_all_settings_flag = bool(reset_all_settings),
                                        no_splash_flag = per_launch_no_splash,
                                        debug_python_flag = bool(debug_python),
                                        debug_python_port_val = cli_option_present({"--debug-python-port"}) ? std::optional<int>(::args::get(debug_python_port)) : std::optional<int>(),
                                        mcp_port_val = per_launch_mcp_port,
                                        no_save_eval_images_flag = bool(no_save_eval_images),
                                        keep_all_checkpoints_flag = bool(keep_all_checkpoints),
                                        no_keep_all_checkpoints_flag = bool(no_keep_all_checkpoints),
                                        session_colors_flag = bool(session_colors),
                                        export_shell = bool(export_sky_shell),
                                        no_export_shell = bool(no_export_sky_shell),
                                        bg_mode_val = parsed_bg_mode,
                                        bg_color_val = parsed_bg_color,
                                        bg_image_path_val = cli_option_present({"--bg-image-path"}) ? std::optional<std::string>(::args::get(bg_image_path)) : std::optional<std::string>(),
                                        random_flag = bool(random),
                                        gut_flag = bool(gut),
                                        undistort_flag = bool(undistort),
                                        enable_sparsity_flag = bool(enable_sparsity),
                                        invert_masks_flag = bool(invert_masks),
                                        no_alpha_as_mask_flag = bool(no_alpha_as_mask),
                                        use_depth_loss_flag = bool(use_depth_loss),
                                        no_depth_auto_generate_flag = bool(no_depth_auto_generate),
                                        use_normal_loss_flag = bool(use_normal_loss),
                                        no_normal_auto_generate_flag = bool(no_normal_auto_generate),
                                        no_error_map_flag = bool(no_error_map),
                                        densify_error_map_val = cli_option_present({"--densify-error-map"})
                                                                    ? std::optional<lfs::core::param::DensifyErrorMap>(::args::get(densify_error_map))
                                                                    : std::optional<lfs::core::param::DensifyErrorMap>(),
                                        bg_equirect_rotation_val = cli_option_present({"--bg-equirect-rotation"})
                                                                       ? std::optional<float>(::args::get(bg_equirect_rotation))
                                                                       : std::optional<float>(),
                                        max_screen_share_val = cli_option_present({"--max-screen-share"})
                                                                   ? std::optional<float>(::args::get(max_screen_share))
                                                                   : std::optional<float>(),
                                        screen_share_penalty_val = cli_option_present({"--screen-share-penalty"})
                                                                       ? std::optional<float>(::args::get(screen_share_penalty))
                                                                       : std::optional<float>(),
                                        vis_opacity_entropy_reg_val = cli_option_present({"--vis-opacity-entropy-reg"})
                                                                          ? std::optional<float>(::args::get(vis_opacity_entropy_reg))
                                                                          : std::optional<float>(),
                                        sky_nullspace_reg_val = cli_option_present({"--sky-nullspace-reg"})
                                                                    ? std::optional<float>(::args::get(sky_nullspace_reg))
                                                                    : std::optional<float>(),
                                        depth_coherence_reg_val = cli_option_present({"--depth-coherence-reg"})
                                                                      ? std::optional<float>(::args::get(depth_coherence_reg))
                                                                      : std::optional<float>(),
                                        lidar_solid_field_flag = bool(lidar_solid_field),
                                        no_lidar_solid_field_flag = bool(no_lidar_solid_field),
                                        lidar_solid_opacity_val = cli_option_present({"--lidar-solid-opacity"})
                                                                      ? std::optional<float>(::args::get(lidar_solid_opacity))
                                                                      : std::optional<float>(),
                                        no_edge_map_flag = bool(no_edge_map),
                                        eval_steps_val = std::move(eval_steps_val),
                                        freeze_lr_scale_val = cli_option_present({"--freeze-lr-scale"}) ? std::optional<float>(::args::get(freeze_lr_scale)) : std::optional<float>(),
                                        exclude_export_flag = bool(exclude_export),
                                        save_project_at_iteration_val = std::move(save_project_at_iteration_val),
                                        save_project_path_val =
                                            cli_option_present({"--save-project-path"})
                                                ? std::optional<std::string>(::args::get(save_project_path))
                                                : std::optional<std::string>(),

                                        output_path_explicit_val = cli_option_present({"-o", "--output-path"}),
                                        output_name_val = cli_option_present({"--output-name"}) ? std::optional<std::string>(::args::get(output_name)) : std::optional<std::string>()]() {
                auto& opt = params.optimization;
                auto& svs = params.server;
                auto& ds = params.dataset;

                std::vector<const char*> opt_keys;
                std::vector<const char*> ds_keys;
                auto note_opt = [&](const char* key, const bool present) {
                    if (present)
                        opt_keys.push_back(key);
                };
                auto note_ds = [&](const char* key, const bool present) {
                    if (present)
                        ds_keys.push_back(key);
                };

                // Simple lambdas to apply if flag/value exists
                auto setVal = [](const auto& flag, auto& target) {
                    if (flag)
                        target = *flag;
                };

                auto setFlag = [](bool flag, auto& target) {
                    if (flag)
                        target = true;
                };

                if (training_profile_val) {
                    opt.apply_training_profile(*training_profile_val);
                }

                const auto schedule = training_schedule_val
                                          ? lfs::core::param::canonical_training_schedule_name(*training_schedule_val)
                                          : std::string_view{};
                if (schedule == lfs::core::param::kTrainingScheduleLinear || iterations_val || steps_scaler_val) {
                    // Also over a config file that an automatic run saved.
                    if (opt.fast_schedule)
                        opt.apply_classic_mrnf_schedule_defaults();
                    opt.training_schedule = std::string(lfs::core::param::kTrainingScheduleLinear);
                } else if (schedule == lfs::core::param::kTrainingScheduleFast) {
                    opt.training_schedule = std::string(lfs::core::param::kTrainingScheduleFast);
                }
                if (steps_scaler_val) {
                    opt.steps_scaler = *steps_scaler_val;
                    opt.image_count_scaler = 1.f;
                }
                opt.apply_step_scaling();

                // Apply all overrides
                setVal(iterations_val, opt.iterations);
                params.cli_iterations_set =
                    iterations_val.has_value();
                params.cli_step_values_set = iterations_val.has_value() ||
                                             sh_degree_interval_val.has_value() ||
                                             morton_reorder_interval_val.has_value() ||
                                             color_variance_warmup_iters_val.has_value() ||
                                             (eval_steps_val && !eval_steps_val->empty());
                // The other step flags keep the linear steps too.
                if (!training_schedule_val && params.cli_step_values_set && !opt.fast_schedule)
                    opt.training_schedule = std::string(lfs::core::param::kTrainingScheduleLinear);
                note_opt("iterations", iterations_val.has_value());
                setVal(resize_factor_val, ds.resize_factor);
                note_ds("resize_factor", resize_factor_explicit);
                setVal(max_width_val, ds.max_width);
                note_ds("max_width", max_width_explicit);
                setVal(min_track_length_val, ds.min_track_length);
                note_ds("min_track_length", min_track_length_val.has_value());
                setVal(dataloader_seed_val, ds.dataloader_seed);
                note_ds("dataloader_seed", dataloader_seed_val.has_value());
                if (no_cpu_cache_flag)
                    ds.loading_params.use_cpu_memory = false;
                setFlag(use_16bit_flag, ds.loading_params.use_16bit_color);
                setVal(sharpen_kernel_val, ds.loading_params.sharpen.kernel);
                setVal(sharpen_amount_val, ds.loading_params.sharpen.amount);
                setVal(sharpen_radius_val, ds.loading_params.sharpen.radius);
                setVal(sharpen_threshold_val, ds.loading_params.sharpen.threshold);
                setVal(input_lut_val, ds.loading_params.input_lut);
                if (sharpen_radius_val && ds.loading_params.sharpen.kernel != lfs::core::SharpenKernel::Usm)
                    LOG_WARN("--sharpen-radius only applies to the usm kernel; {} ignores it",
                             lfs::core::sharpen_kernel_name(ds.loading_params.sharpen.kernel));
                setVal(max_cap_val, opt.max_cap);
                setVal(tcp_server_connection_port_val, svs.tcp_server_connection_port);
                setVal(tcp_broadcast_connection_port_val, svs.tcp_broadcast_connection_port);
                setFlag(tcp_connection_flag, svs.tcp_connection);
                setVal(images_folder_val, ds.images);
                setVal(test_every_val, ds.test_every);
                setVal(thin_structure_weight_val, opt.thin_structure_weight);
                setVal(late_lr_anneal_val, opt.late_lr_anneal);
                setVal(gradient_loss_weight_val, opt.gradient_loss_weight);
                setVal(densify_structure_weight_val, opt.densify_structure_weight);
                setVal(color_variance_weight_val, opt.color_variance_weight);
                if (color_variance_warmup_iters_val)
                    opt.color_variance_warmup_iters = static_cast<size_t>(*color_variance_warmup_iters_val);
                if (opacity_decay_rendered_only_flag)
                    opt.opacity_decay_rendered_only = true;
                if (crop_flag)
                    opt.crop_to_cropbox = true;
                if (no_opacity_decay_rendered_only_flag)
                    opt.opacity_decay_rendered_only = false;
                setVal(sh_degree_interval_val, opt.sh_degree_interval);
                if (morton_reorder_interval_val) {
                    opt.morton_reorder_interval = static_cast<size_t>(*morton_reorder_interval_val);
                }
                setVal(sh_degree_val, opt.sh_degree);
                setVal(min_opacity_val, opt.min_opacity);
                setVal(cropbox_lr_scale_val, opt.cropbox_lr_scale);
                setVal(cropbox_loss_weight_val, opt.cropbox_loss_weight);
                setVal(cropbox_growth_inside_val, opt.cropbox_growth_inside);
                setVal(init_num_pts_val, opt.init_num_pts);
                setVal(init_extent_val, opt.init_extent);
                setVal(init_mesh_resolution_val, opt.init_mesh_resolution);
                setVal(noise_infill_mesh_val, opt.noise_infill_mesh);
                setVal(strategy_val, opt.strategy);
                setVal(timelapse_images_val, ds.timelapse_images);
                setVal(timelapse_every_val, ds.timelapse_every);
                setVal(output_name_val, ds.output_name);
                ds.output_path_explicit = output_path_explicit_val;
                if (!save_project_at_iteration_val.empty())
                    params.save_project_at_iteration = save_project_at_iteration_val;
                if (save_project_path_val) {
                    params.save_project_path =
                        lfs::core::utf8_to_path(*save_project_path_val);
                }

                // Sparsity parameters
                setVal(popspa_target_count_val, opt.popspa_target_count);

                // Perf / profiling
                setFlag(perf_bench_flag, opt.perf_bench);
                setVal(perf_bench_warmup_val, opt.perf_bench_warmup);
                setVal(profile_start_val, opt.profile_start_iter);
                setVal(profile_stop_val, opt.profile_stop_iter);

                setFlag(enable_mip_flag, opt.mip_filter);
                setFlag(use_bilateral_grid_flag, opt.use_bilateral_grid);
                setFlag(use_exposure_correction_flag, opt.use_exposure_correction);
                if (no_exposure_correction_flag)
                    opt.use_exposure_correction = false;
                setFlag(pose_opt_flag, opt.pose_opt);
                if (no_calibration_correction_flag)
                    opt.calibration_correction = false;
                setFlag(use_ppisp_flag, opt.use_ppisp);
                if (no_ppisp_exif_exposure_flag)
                    opt.ppisp_exposure_from_exif = false;
                setFlag(ppisp_controller_flag, opt.ppisp_use_controller);
                setFlag(ppisp_freeze_from_sidecar_flag, opt.ppisp_freeze_from_sidecar);
                if (ppisp_sidecar_path_val) {
                    opt.ppisp_sidecar_path = lfs::core::utf8_to_path(*ppisp_sidecar_path_val);
                }
                if (opt.ppisp_use_controller)
                    opt.use_ppisp = true;
                if (opt.ppisp_freeze_from_sidecar)
                    opt.use_ppisp = true;
                setFlag(enable_eval_flag, opt.enable_eval);
                setFlag(eval_all_flag, opt.eval_all);
                setFlag(eval_all_flag, opt.enable_eval);
                setFlag(eval_flip_flag, opt.eval_flip);
                setFlag(eval_green_infill_flag, opt.eval_green_infill);
                setFlag(eval_green_infill_flag, opt.enable_eval);
                setVal(eval_space_val, opt.eval_space);
                setVal(eval_bit_depth_val, opt.eval_bit_depth);
                setVal(eval_mask_val, opt.eval_mask);
                setVal(eval_mask_opacity_val, opt.eval_mask_opacity);
                setVal(eval_mask_report_val, opt.eval_mask_report);
                if (eval_mask_val && eval_mask_val->empty())
                    opt.eval_mask_report.clear();
                setFlag(no_download_flag, params.no_download);
                setFlag(headless_flag, opt.headless);
                setFlag(auto_train_flag, opt.auto_train);
                setFlag(safe_mode_flag, params.safe_mode);
                setFlag(reset_preferences_flag, params.reset_preferences);
                setFlag(reset_layout_flag, params.reset_layout);
                setFlag(reset_all_settings_flag, params.reset_all_settings);
                apply_per_launch_ui_flags(params, no_splash_flag, mcp_port_val);
                setFlag(debug_python_flag, opt.debug_python);
                setVal(debug_python_port_val, opt.debug_python_port);
                if (no_save_eval_images_flag)
                    opt.enable_save_eval_images = false;
                if (keep_all_checkpoints_flag)
                    opt.keep_all_checkpoints = true;
                if (no_keep_all_checkpoints_flag)
                    opt.keep_all_checkpoints = false;
                setFlag(session_colors_flag, opt.session_colors);
                if (export_shell)
                    opt.export_sky_shell = true;
                if (no_export_shell)
                    opt.export_sky_shell = false;
                if (bg_mode_val) {
                    opt.bg_mode = *bg_mode_val;
                    opt.bg_modulation = *bg_mode_val == lfs::core::param::BackgroundMode::Modulation;
                }
                setVal(bg_color_val, opt.bg_color);
                if (bg_color_val) {
                    params.cli_bg_color_set = true;
                }
                if (bg_image_path_val) {
                    opt.bg_image_path = lfs::core::utf8_to_path(*bg_image_path_val);
                }
                if (bg_equirect_rotation_val) {
                    opt.bg_equirect_rotation = *bg_equirect_rotation_val;
                    opt.bg_equirect_auto_rotation = false;
                }
                setFlag(random_flag, opt.random);
                setFlag(gut_flag, opt.gut);
                setFlag(undistort_flag, opt.undistort);
                setFlag(enable_sparsity_flag, opt.enable_sparsity);
                if (no_error_map_flag)
                    opt.use_error_map = false;
                setVal(densify_error_map_val, opt.densify_error_map);
                setVal(max_screen_share_val, opt.max_screen_share);
                setVal(screen_share_penalty_val, opt.screen_share_penalty);
                setVal(vis_opacity_entropy_reg_val, opt.vis_opacity_entropy_reg);
                setVal(sky_nullspace_reg_val, opt.sky_nullspace_reg);
                setVal(depth_coherence_reg_val, opt.depth_coherence_reg);
                setFlag(lidar_solid_field_flag, opt.lidar_solid_field);
                if (no_lidar_solid_field_flag)
                    opt.lidar_solid_field = false;
                setVal(lidar_solid_opacity_val, opt.lidar_solid_opacity);
                if (no_edge_map_flag)
                    opt.use_edge_map = false;
                if (eval_steps_val && !eval_steps_val->empty()) {
                    opt.eval_steps = *eval_steps_val;
                }
                setVal(freeze_lr_scale_val, params.freeze_lr_scale);
                setFlag(exclude_export_flag, params.exclude_frozen_add_splats_from_export);

                // Mask parameters
                setVal(mask_mode_val, opt.mask_mode);
                setFlag(invert_masks_flag, opt.invert_masks);
                if (no_alpha_as_mask_flag)
                    opt.use_alpha_as_mask = false;
                if (camera_mask_given) {
                    ds.camera_masks = camera_masks_val;
                    if (!ds.camera_masks.empty() && !mask_mode_val.has_value() &&
                        opt.mask_mode == lfs::core::param::MaskMode::None) {
                        opt.mask_mode = lfs::core::param::MaskMode::Ignore;
                    }
                }
                setFlag(use_depth_loss_flag, opt.use_depth_loss);
                setVal(depth_loss_weight_val, opt.depth_loss_weight);
                if (depth_loss_mode_val) {
                    opt.depth_loss_mode = *depth_loss_mode_val;
                }
                if (no_depth_auto_generate_flag)
                    opt.depth_auto_generate = false;
                setFlag(surface_depth_flag, opt.surface_consistent_depth);
                if (no_surface_depth_flag)
                    opt.surface_consistent_depth = false;
                setVal(lidar_depth_weight_val, opt.lidar_depth_weight);
                setVal(lidar_depth_late_floor_val, opt.lidar_depth_late_floor);
                setFlag(use_normal_loss_flag, opt.use_normal_loss);
                if (no_normal_auto_generate_flag)
                    opt.normal_auto_generate = false;
                setVal(normal_loss_weight_val, opt.normal_loss_weight);
                setVal(normal_prior_depth_weight_val, opt.normal_prior_depth_weight);
                setVal(normal_consistency_weight_val, opt.normal_consistency_weight);
                setVal(normal_flatten_weight_val, opt.normal_flatten_weight);
                setVal(normal_start_fraction_val, opt.normal_start_fraction);
                setVal(normal_end_fraction_val, opt.normal_end_fraction);
                if (ppisp_holdout_appearance_val) {
                    opt.ppisp_holdout_appearance = *lfs::core::param::ppisp_holdout_appearance_from_string(*ppisp_holdout_appearance_val);
                }
                if (normal_loss_space_val)
                    opt.normal_loss_space = *normal_loss_space_val;
                setFlag(flat_init_flag, opt.flat_init);
                setVal(flat_init_ratio_val, opt.flat_init_ratio);
                setVal(flat_init_tangent_scale_val, opt.flat_init_tangent_scale);
                setVal(max_flatness_ratio_val, opt.max_flatness_ratio);
                setVal(max_elongation_ratio_val, opt.max_elongation_ratio);
                setFlag(use_lidar_priors_flag, opt.use_lidar_priors);
                // Also propagate to dataset config for loading
                ds.invert_masks = opt.invert_masks;
                ds.mask_threshold = opt.mask_threshold;
                setVal(centralize_val, ds.centralize_dataset);

                // Python scripts
                if (python_scripts_val) {
                    for (const auto& script : *python_scripts_val) {
                        params.python_scripts.emplace_back(lfs::core::utf8_to_path(script));
                    }
                }

                note_ds("images", images_folder_val.has_value());
                note_ds("test_every", test_every_val.has_value());
                note_ds("timelapse_images", timelapse_images_val.has_value());
                note_ds("timelapse_every", timelapse_every_val.has_value());
                note_ds("output_name", output_name_val.has_value());
                note_ds("invert_masks", invert_masks_flag);
                note_ds("camera_masks", camera_mask_given);
                note_ds("centralize_dataset", centralize_val.has_value());
                note_opt("max_cap", max_cap_val.has_value());
                note_opt("thin_structure_weight", thin_structure_weight_val.has_value());
                note_opt("late_lr_anneal", late_lr_anneal_val.has_value());
                note_opt("gradient_loss_weight", gradient_loss_weight_val.has_value());
                note_opt("densify_structure_weight", densify_structure_weight_val.has_value());
                note_opt("color_variance_weight", color_variance_weight_val.has_value());
                note_opt("color_variance_warmup_iters", color_variance_warmup_iters_val.has_value());
                note_opt("opacity_decay_rendered_only", opacity_decay_rendered_only_flag || no_opacity_decay_rendered_only_flag);
                note_opt("steps_scaler", steps_scaler_val.has_value());
                note_opt("sh_degree_interval", sh_degree_interval_val.has_value());
                note_opt("morton_reorder_interval", morton_reorder_interval_val.has_value());
                note_opt("sh_degree", sh_degree_val.has_value());
                note_opt("min_opacity", min_opacity_val.has_value());
                note_opt("cropbox_lr_scale", cropbox_lr_scale_val.has_value());
                note_opt("cropbox_loss_weight", cropbox_loss_weight_val.has_value());
                note_opt("cropbox_growth_inside", cropbox_growth_inside_val.has_value());
                note_opt("crop_to_cropbox", crop_flag);
                note_opt("init_num_pts", init_num_pts_val.has_value());
                note_opt("init_extent", init_extent_val.has_value());
                note_opt("init_mesh_resolution", init_mesh_resolution_val.has_value());
                note_opt("noise_infill_mesh", noise_infill_mesh_val.has_value());
                note_opt("strategy", strategy_val.has_value());
                note_opt("popspa_target_count", popspa_target_count_val.has_value());
                note_opt("perf_bench", perf_bench_flag);
                note_opt("perf_bench_warmup", perf_bench_warmup_val.has_value());
                note_opt("profile_start_iter", profile_start_val.has_value());
                note_opt("profile_stop_iter", profile_stop_val.has_value());
                note_opt("mip_filter", enable_mip_flag);
                note_opt("use_bilateral_grid", use_bilateral_grid_flag);
                note_opt("use_exposure_correction",
                         use_exposure_correction_flag || no_exposure_correction_flag);
                note_opt("pose_opt", pose_opt_flag);
                note_opt("calibration_correction", no_calibration_correction_flag);
                note_opt("use_ppisp", use_ppisp_flag || ppisp_controller_flag ||
                                          ppisp_freeze_from_sidecar_flag);
                note_opt("ppisp_use_controller", ppisp_controller_flag);
                note_opt("ppisp_freeze_from_sidecar", ppisp_freeze_from_sidecar_flag);
                note_opt("ppisp_sidecar_path", ppisp_sidecar_path_val.has_value());
                note_opt("enable_eval", enable_eval_flag || eval_all_flag || eval_green_infill_flag);
                note_opt("eval_all", eval_all_flag);
                note_opt("eval_flip", eval_flip_flag);
                note_opt("eval_green_infill", eval_green_infill_flag);
                note_opt("eval_space", eval_space_val.has_value());
                note_opt("eval_bit_depth", eval_bit_depth_val.has_value());
                note_opt("eval_mask", eval_mask_val.has_value());
                note_opt("eval_mask_opacity", eval_mask_opacity_val.has_value());
                note_opt("eval_mask_report", eval_mask_report_val.has_value() || (eval_mask_val && eval_mask_val->empty()));
                note_opt("headless", headless_flag);
                note_opt("auto_train", auto_train_flag);
                note_opt("no_splash", no_splash_flag);
                note_opt("debug_python", debug_python_flag);
                note_opt("debug_python_port", debug_python_port_val.has_value());
                note_opt("enable_save_eval_images", no_save_eval_images_flag);
                note_opt("keep_all_checkpoints", keep_all_checkpoints_flag || no_keep_all_checkpoints_flag);
                note_opt("session_colors", session_colors_flag);
                note_opt("export_sky_shell", export_shell || no_export_shell);
                note_opt("bg_mode", bg_mode_val.has_value());
                note_opt("bg_modulation", bg_mode_val.has_value());
                note_opt("bg_color", bg_color_val.has_value());
                note_opt("bg_image_path", bg_image_path_val.has_value());
                note_opt("bg_equirect_rotation", bg_equirect_rotation_val.has_value());
                note_opt("bg_equirect_auto_rotation", bg_equirect_rotation_val.has_value());
                note_opt("random", random_flag);
                note_opt("gut", gut_flag);
                note_opt("undistort", undistort_flag);
                note_opt("enable_sparsity", enable_sparsity_flag);
                note_opt("use_error_map", no_error_map_flag);
                note_opt("densify_error_map", densify_error_map_val.has_value());
                note_opt("max_screen_share", max_screen_share_val.has_value());
                note_opt("screen_share_penalty", screen_share_penalty_val.has_value());
                note_opt("use_edge_map", no_edge_map_flag);
                note_opt("eval_steps", eval_steps_val && !eval_steps_val->empty());
                note_opt("mask_mode", mask_mode_val.has_value());
                note_opt("invert_masks", invert_masks_flag);
                note_opt("use_alpha_as_mask", no_alpha_as_mask_flag);
                note_opt("use_depth_loss", use_depth_loss_flag);
                note_opt("depth_loss_weight", depth_loss_weight_val.has_value());
                note_opt("depth_loss_mode", depth_loss_mode_val.has_value());
                note_opt("depth_loss_mode_v2", depth_loss_mode_val.has_value());
                note_opt("depth_auto_generate", no_depth_auto_generate_flag);
                note_opt("surface_consistent_depth", surface_depth_flag || no_surface_depth_flag);
                note_opt("lidar_depth_weight", lidar_depth_weight_val.has_value());
                note_opt("lidar_depth_late_floor", lidar_depth_late_floor_val.has_value());
                note_opt("use_normal_loss", use_normal_loss_flag);
                note_opt("normal_auto_generate", no_normal_auto_generate_flag);
                note_opt("normal_loss_weight", normal_loss_weight_val.has_value());
                note_opt("normal_prior_depth_weight", normal_prior_depth_weight_val.has_value());
                note_opt("normal_consistency_weight", normal_consistency_weight_val.has_value());
                note_opt("normal_flatten_weight", normal_flatten_weight_val.has_value());
                note_opt("normal_start_fraction", normal_start_fraction_val.has_value());
                note_opt("normal_end_fraction", normal_end_fraction_val.has_value());
                note_opt("ppisp_holdout_appearance", ppisp_holdout_appearance_val.has_value());
                note_opt("normal_loss_space", normal_loss_space_val.has_value());
                note_opt("training_profile", training_profile_val.has_value());
                note_opt("training_schedule", training_schedule_val.has_value());
                note_opt("flat_init", flat_init_flag);
                note_opt("flat_init_ratio", flat_init_ratio_val.has_value());
                note_opt("flat_init_tangent_scale", flat_init_tangent_scale_val.has_value());
                note_opt("max_flatness_ratio", max_flatness_ratio_val.has_value());
                note_opt("max_elongation_ratio", max_elongation_ratio_val.has_value());
                note_opt("use_lidar_priors", use_lidar_priors_flag);
                note_opt("lidar_solid_field", lidar_solid_field_flag || no_lidar_solid_field_flag);
                note_opt("lidar_solid_opacity", lidar_solid_opacity_val.has_value());

                if (!opt_keys.empty()) {
                    const auto serialized = opt.to_json();
                    nlohmann::json cli_opt;
                    for (const char* key : opt_keys) {
                        if (serialized.contains(key)) {
                            cli_opt[key] = serialized[key];
                            continue;
                        }
                        if (std::string_view(key) == "bg_image_path")
                            cli_opt[key] = lfs::core::path_to_utf8(opt.bg_image_path);
                        else if (std::string_view(key) == "depth_loss_mode_v2")
                            cli_opt[key] = "";
                    }
                    if (!cli_opt.empty()) {
                        lfs::core::param::merge_explicit_json_overlay(
                            params.overrides.optimization_json, cli_opt.dump());
                    }
                }
                const bool loading_given = no_cpu_cache_flag || use_16bit_flag || sharpen_kernel_val || sharpen_amount_val ||
                                           sharpen_radius_val || sharpen_threshold_val || input_lut_val;
                if (!ds_keys.empty() || loading_given) {
                    const auto serialized = ds.to_json();
                    nlohmann::json cli_ds;
                    for (const char* key : ds_keys) {
                        if (serialized.contains(key))
                            cli_ds[key] = serialized[key];
                        else if (std::string_view(key) == "centralize_dataset")
                            cli_ds[key] = ds.centralize_dataset;
                        else if (std::string_view(key) == "camera_masks")
                            cli_ds[key] = nlohmann::json::array();
                    }
                    if (no_cpu_cache_flag)
                        cli_ds["loading_params"]["use_cpu_memory"] = false;
                    if (use_16bit_flag)
                        cli_ds["loading_params"]["use_16bit_color"] = true;
                    const auto& loading = serialized["loading_params"];
                    if (sharpen_kernel_val)
                        cli_ds["loading_params"]["sharpen_kernel"] = loading["sharpen_kernel"];
                    if (sharpen_amount_val)
                        cli_ds["loading_params"]["sharpen_amount"] = loading["sharpen_amount"];
                    if (sharpen_radius_val)
                        cli_ds["loading_params"]["sharpen_radius"] = loading["sharpen_radius"];
                    if (sharpen_threshold_val)
                        cli_ds["loading_params"]["sharpen_threshold"] = loading["sharpen_threshold"];
                    if (input_lut_val)
                        cli_ds["loading_params"]["input_lut"] = loading["input_lut"];
                    if (!cli_ds.empty()) {
                        lfs::core::param::merge_explicit_json_overlay(
                            params.overrides.dataset_json, cli_ds.dump());
                    }
                }
            };

            return std::make_tuple(ParseResult::Success, apply_cmd_overrides);

        } catch (const std::exception& e) {
            return std::unexpected(std::format("Unexpected error during argument parsing: {}", e.what()));
        }
    }

    std::vector<std::string> convert_args(int argc, const char* const argv[]) {
        return std::vector<std::string>(argv, argv + argc);
    }
} // anonymous namespace

// Public interface
std::vector<lfs::core::args::TrainingFlag> lfs::core::args::training_flags() {
    std::vector<TrainingFlag> flags;
    lfs::core::param::TrainingParameters params;
    (void)parse_arguments({}, params, false, true, [&](::args::ArgumentParser& parser) {
        for (const auto* const flag : parser.Group::GetAllFlags()) {
            const auto first = flags.size();
            for (const auto& name : flag->GetMatcher().GetFlagStrings()) {
                const auto spelling = name.isShort ? std::string{'-', name.shortFlag} : "--" + name.longFlag;
                flags.push_back({spelling, flag->NumberOfArguments().max > 0,
                                 flags.size() == first ? spelling : flags[first].canonical_name});
            }
        }
    });
    return flags;
}

const lfs::core::args::TrainingFlag* lfs::core::args::training_flag(const std::string_view argument) {
    static const auto flags = training_flags();
    const auto name = argument.substr(0, argument.find('='));
    for (const auto& flag : flags) {
        if (name == flag.name || (flag.takes_value && flag.name.size() == 2 &&
                                  argument.starts_with(flag.name)))
            return &flag;
    }
    return nullptr;
}

std::expected<std::unique_ptr<lfs::core::param::TrainingParameters>, std::string>
lfs::core::args::parse_args_and_params(int argc, const char* const argv[], const bool create_output_directory, const bool validate_only) {

    auto params = std::make_unique<lfs::core::param::TrainingParameters>();
    auto args = convert_args(argc, argv);

    if (args.size() >= 2 && !args[1].starts_with('-') &&
        args[1] != "convert" && args[1] != "voxelize" && args[1] != "eval" &&
        args[1] != "batch-train" && args[1] != "mesh2splat" &&
        args[1] != "mesh-to-splat" && args[1] != "preprocess" && args[1] != "mask-video" &&
        args[1] != "compare" && args[1] != "plugin" && args[1] != "portal") {
        const std::filesystem::path p = lfs::core::utf8_to_path(args[1]);
        std::error_code ec;
        if (lfs::core::native_fs::exists(p, ec))
            args.insert(args.begin() + 1, "-v");
    }

    // Allow multiple space-separated paths after -v/--view (e.g. -v a.ply b.ply)
    // by expanding consecutive non-flag tokens into repeated -v entries.
    for (size_t i = 1; i < args.size(); ++i) {
        const auto& arg = args[i];
        const bool is_view_separate = (arg == "-v" || arg == "--view");
        const bool is_view_joined =
            arg.starts_with("--view=") ||
            (arg.size() > 2 && arg[0] == '-' && arg[1] == 'v');
        if (!is_view_separate && !is_view_joined)
            continue;
        if (is_view_separate) {
            if (i + 1 >= args.size() || args[i + 1].starts_with('-'))
                continue;
            ++i;
        }
        while (i + 1 < args.size() && !args[i + 1].starts_with('-')) {
            args.insert(args.begin() + static_cast<std::ptrdiff_t>(i + 1), "-v");
            i += 2;
        }
    }

    auto parse_result = parse_arguments(args, *params, create_output_directory, validate_only);
    const std::string& strategy = params->optimization.strategy;
    const std::string& config_file = params->optimization.config_file;

    if (!parse_result) {
        return std::unexpected(parse_result.error());
    }

    const auto [result, apply_overrides] = *parse_result;
    if (result == ParseResult::Help) {
        if (validate_only) {
            return std::unexpected("Help requested in training arguments");
        }
        std::exit(0);
    }

    // Load from --config or use hardcoded defaults
    if (!config_file.empty()) {
        const auto opt_result = lfs::core::param::read_optim_params_from_json(
            lfs::core::utf8_to_path(config_file), params->overrides);
        if (!opt_result) {
            return std::unexpected(std::format("Config load failed: {}", opt_result.error()));
        }
        params->optimization = *opt_result;

        if (!strategy.empty() &&
            !lfs::core::param::strategy_names_match(strategy, params->optimization.strategy)) {
            return std::unexpected("--strategy conflicts with config file");
        }
    } else {
        if (lfs::core::param::is_mrnf_strategy(strategy))
            params->optimization = lfs::core::param::OptimizationParameters::mrnf_defaults();
        else if (strategy == "igs+")
            params->optimization = lfs::core::param::OptimizationParameters::igs_plus_defaults();
        else if (strategy == "mcmc")
            params->optimization = lfs::core::param::OptimizationParameters::mcmc_defaults();
        else
            params->optimization = lfs::core::param::OptimizationParameters::mrnf_defaults();
    }

    params->dataset.loading_params = lfs::core::param::LoadingParams{};

    const auto flag_given = [&args](const std::string_view flag) {
        return std::ranges::any_of(args, [flag](const std::string& arg) {
            return arg == flag || (arg.starts_with(flag) && arg.size() > flag.size() && arg[flag.size()] == '=');
        });
    };
    const auto flag_value = [&args](const std::string_view flag)
        -> std::optional<std::string_view> {
        const std::string joined = std::string(flag) + "=";
        for (size_t i = 0; i < args.size(); ++i) {
            if (args[i] == flag && i + 1 < args.size())
                return args[i + 1];
            if (args[i].starts_with(joined))
                return std::string_view(args[i]).substr(joined.size());
        }
        return std::nullopt;
    };
    if (const auto value = flag_value("--sh-degree-interval");
        value && !value->empty() && value->front() == '-') {
        return std::unexpected(std::format(
            "sh_degree_interval must be positive (got {})", *value));
    }

    if (apply_overrides) {
        apply_overrides();
    }
    // A resumed project may hold its own mesh; the trainer checks that one when it starts.
    if (params->optimization.eval_green_infill && !params->resume_project && !params->resume_checkpoint &&
        !lfs::core::param::eval_green_infill_mesh(params->optimization)) {
        return std::unexpected(std::string(lfs::core::param::kEvalGreenInfillNeedsMesh));
    }
    const auto validate_cli_nonnegative = [&flag_given](
                                              const std::string_view flag,
                                              const std::string_view name,
                                              const float value) -> std::optional<std::string> {
        if (!flag_given(flag))
            return std::nullopt;
        if (!std::isfinite(value) || value < 0.0f)
            return std::format("{} must be finite and nonnegative (got {})", name, value);
        return std::nullopt;
    };
    if (auto error = validate_cli_nonnegative(
            "--normal-loss-weight", "normal_loss_weight", params->optimization.normal_loss_weight))
        return std::unexpected("ERROR: " + *error);
    if (auto error = validate_cli_nonnegative("--normal-consistency-weight", "normal_consistency_weight",
                                              params->optimization.normal_consistency_weight))
        return std::unexpected("ERROR: " + *error);
    if (auto error = validate_cli_nonnegative("--normal-flatten-weight", "normal_flatten_weight",
                                              params->optimization.normal_flatten_weight))
        return std::unexpected("ERROR: " + *error);
    if (auto error = validate_cli_nonnegative("--vis-opacity-entropy-reg", "vis_opacity_entropy_reg",
                                              params->optimization.vis_opacity_entropy_reg))
        return std::unexpected("ERROR: " + *error);
    if (auto error = validate_cli_nonnegative("--sky-nullspace-reg", "sky_nullspace_reg",
                                              params->optimization.sky_nullspace_reg))
        return std::unexpected("ERROR: " + *error);
    if (auto error = validate_cli_nonnegative("--depth-coherence-reg", "depth_coherence_reg",
                                              params->optimization.depth_coherence_reg))
        return std::unexpected("ERROR: " + *error);
    if (auto error = validate_cli_nonnegative("--lidar-solid-opacity", "lidar_solid_opacity",
                                              params->optimization.lidar_solid_opacity))
        return std::unexpected("ERROR: " + *error);
    if (flag_given("--max-screen-share") &&
        (!std::isfinite(params->optimization.max_screen_share) ||
         params->optimization.max_screen_share < 0.0f || params->optimization.max_screen_share > 1.0f))
        return std::unexpected(std::format(
            "ERROR: max_screen_share must be finite and within [0, 1] (got {})",
            params->optimization.max_screen_share));
    if (flag_given("--eval-steps") && !params->optimization.enable_eval)
        return std::unexpected("--eval-steps needs --eval or --eval-all; without them no evaluation runs");
    const bool resuming = params->resume_project || params->resume_checkpoint;
    if (flag_given("--eval-space") && !params->optimization.undistort && !resuming) {
        return std::unexpected(
            "--eval-space needs --undistort; without it both spaces are identical");
    }
    if (flag_given("--eval-mask") && !params->optimization.enable_eval)
        return std::unexpected("--eval-mask needs --eval or --eval-all; without them no evaluation runs");
    if (flag_given("--eval-flip") && !params->optimization.enable_eval && !params->resume_project &&
        !params->resume_checkpoint)
        return std::unexpected("--eval-flip needs --eval or --eval-all; without them no evaluation runs");
    if (flag_given("--eval-mask-report") && !params->optimization.enable_eval && !resuming)
        return std::unexpected("--eval-mask-report needs --eval or --eval-all; without them no evaluation runs");
    if (flag_given("--eval-mask-report") && params->optimization.eval_mask.empty() && !resuming)
        return std::unexpected("--eval-mask-report needs --eval-mask");
    if (params->optimization.eval_all && flag_given("--test-every"))
        return std::unexpected("--test-every selects held-out images; --eval-all trains on every image and evaluates all of them");
    if (params->temporal_training)
        params->apply_temporal_defaults();

    if (const auto cm_error = lfs::core::param::resolve_camera_mask_mode(*params, flag_given("--mask-mode"));
        !cm_error.empty())
        return std::unexpected("ERROR: " + cm_error);
    if (auto error = params->validate(); !error.empty())
        return std::unexpected("ERROR: " + error);
    const auto& input_lut = params->dataset.loading_params.input_lut;
    if (flag_given("--input-lut") && input_lut.empty())
        return std::unexpected("ERROR: --input-lut requires builtin:<id> or the path of a .cube file");
    if (const auto problem = lfs::core::param::check_input_lut(input_lut))
        return std::unexpected("ERROR: --input-lut: " + *problem);
    if (params->temporal_training && create_output_directory && !validate_only) {
        if (auto error = ensure_training_output_directory(params->dataset.output_path))
            return std::unexpected(*error);
    }

    return params;
}

namespace {
    constexpr const char* CONVERT_HELP_HEADER = "LichtFeld Studio - Convert splat files between formats\n";
    constexpr const char* CONVERT_HELP_FOOTER =
        "\n"
        "EXAMPLES:\n"
        "  LichtFeld-Studio convert input.ply output.spz --sh-degree 0\n"
        "  LichtFeld-Studio convert input.ply output.spz --spz-version 3\n"
        "  LichtFeld-Studio convert input.ply -f html\n"
        "  LichtFeld-Studio convert ./splats/ -f sog --sh-degree 2\n"
        "  LichtFeld-Studio convert project.licht output.ply\n"
        "\n"
        "SUPPORTED FORMATS:\n"
        "  Input:  .ply, .sog, .ssog, lod-meta.json, .spz, .glb (SPZ glTF), .usd, .usda, .usdc, .usdz, .rad, .resume (checkpoint),\n"
        "          .licht (visible splat nodes of a project with their transforms and enabled crops), .trigsbin, .asog\n"
        "  Output: .ply, .sog, .ssog, .spz, .glb, .usd, .usda, .usdc, .html, .rad, .licht, .trigsbin, .asog\n"
        "  SPZ:    --spz-version 4 (default, zstd) or 3 (legacy gzip)\n"
        "  Metadata: --no-provenance strips identifying metadata; a minimal build stamp is always embedded\n"
        "  Scripts:  --capabilities prints stable feature identifiers, one per line\n"
        "\n";

    constexpr std::string_view CONVERT_OUTPUT_FORMATS = "ply, sog, ssog, spz, glb, html, usd, usda, usdc, rad, licht, trigsbin, asog";

    // Identifiers for scripts and plugins. Never reword one; add a new identifier
    // when the behavior it names changes.
    constexpr const char* CONVERT_CAPABILITIES = "visible-project-splats-v1\ntemporal-training-v1\ntemporal-ply-sequence-v1\ntrigsbin-v1\n";

    constexpr const char* MESH2SPLAT_HELP_HEADER = "LichtFeld Studio - Convert mesh files to Gaussian splats\n";
    constexpr const char* MESH2SPLAT_HELP_FOOTER =
        "\n"
        "EXAMPLES:\n"
        "  LichtFeld-Studio mesh2splat model.obj -o model_splat.ply\n"
        "  LichtFeld-Studio mesh2splat model.glb output.spz --resolution 1024 --sigma 0.65\n"
        "  LichtFeld-Studio mesh2splat model.glb -o ./splats/model -f ply,spz,html --overwrite\n"
        "  LichtFeld-Studio mesh2splat ./meshes/ -o ./splats/ -f ply,spz --overwrite\n"
        "\n"
        "SUPPORTED FORMATS:\n"
        "  Input:  .obj, .fbx, .gltf, .glb, .stl, .dae, .3ds, .ply\n"
        "  Output: .ply, .sog, .ssog, .spz, .glb, .usd, .usda, .usdc, .html, .rad\n"
        "  Multiple output formats: pass a comma-separated list to --format\n"
        "  Metadata: --no-provenance strips identifying metadata; a minimal build stamp is always embedded\n"
        "\n";

    constexpr const char* PREPROCESS_HELP_HEADER = "LichtFeld Studio - Generate dataset depth and normal maps with DA3\n";
    constexpr const char* PREPROCESS_HELP_FOOTER =
        "\n"
        "EXAMPLES:\n"
        "  LichtFeld-Studio preprocess ./data/scene\n"
        "  LichtFeld-Studio preprocess ./data/scene --mode both --overwrite\n"
        "  LichtFeld-Studio preprocess ./data/scene --png-compression 0 --threads 8\n"
        "  LichtFeld-Studio preprocess --download-only\n"
        "\n"
        "OUTPUTS:\n"
        "  depth/<relative-image>.png   16-bit grayscale depth map\n"
        "  normals/<relative-image>.jpg Q95 4:4:4 RGB normal map encoded from [-1,1] to [0,255]\n"
        "  Existing outputs are skipped by default for resumable runs.\n"
        "  Use --overwrite to recreate existing outputs.\n"
        "  PNG compression defaults to level 1; use 0 for fastest/largest files.\n"
        "  The auto-downloaded default model is SHA-256 verified before use.\n"
        "\n"
        "INFERENCE:\n"
        "  Native in-tree DA3METRIC-LARGE (CUDA) using verified .lfw weights.\n"
        "  --inference-backend accepts native (default; auto is an alias).\n"
        "\n";

    std::expected<lfs::core::args::ParsedArgs, std::string> parseConvertArgs(const int argc, const char* const argv[]) {
        namespace core_args = lfs::core::args;
        namespace param = lfs::core::param;

        ::args::ArgumentParser parser(CONVERT_HELP_HEADER, CONVERT_HELP_FOOTER);
        ::args::ValueFlag<double> sequence_fps(parser, "fps", "Sample a temporal model into a new directory of numbered static PLYs at 1-240 FPS", {"sequence-fps"});
        ::args::ValueFlag<double> output_fps(parser, "fps", "Frame rate of an animated delivery file", {"output-fps"});
        ::args::ValueFlag<double> motion_tolerance(parser, "units", "Maximum sampled position error for temporal motion conversion", {"motion-tolerance"});
        ::args::ValueFlag<double> opacity_tolerance(parser, "alpha", "Maximum alpha error from changing the temporal opacity cutoff for ASOG or PLY", {"opacity-tolerance"});
        ::args::HelpFlag help(parser, "help", "Display help menu", {'h', "help"});
        ::args::Positional<std::string> input(parser, "input", "Input file or directory");
        ::args::Positional<std::string> output(parser, "output", "Output file (optional)");
        ::args::ValueFlag<std::string> output_flag(parser, "path", "Output file or SSOG directory", {'o', "output"});
        ::args::ValueFlag<int> sh_degree(parser, "degree", "SH degree [0-3], -1 to keep original (default: -1)", {"sh-degree"});
        ::args::ValueFlag<std::string> format(parser, "format", std::format("Output format: {}", CONVERT_OUTPUT_FORMATS), {'f', "format"});
        ::args::ValueFlag<int> spz_version(parser, "version", "SPZ container version: 3 (legacy gzip) or 4 (zstd, default)", {"spz-version"});
        ::args::Flag no_provenance(parser, "no-provenance", "Strip identifying metadata (export id, timestamps, training info) from outputs; a minimal build stamp is always embedded", {"no-provenance"});
        SogFlags sog_flags(parser);
        LogLevelFlag log_level(parser);
        ::args::ValueFlag<std::string> tiles(parser, "AxB", "Replicate a PLY source across an AxB ground-plane grid (RAD output only)", {"tiles"});
        ::args::ValueFlag<std::string> lod_builder(parser, "builder", "PLY->RAD LOD tree builder: bhatt (default) or octree (hybrid: octree fine levels + similarity-ordered bhatt top, much faster)", {"lod-builder"});
        ::args::Flag rad_stream(parser, "stream", "RAD output: streamable Spark-compatible chunks (default)", {"stream"});
        ::args::Flag rad_none_stream(parser, "none-stream", "RAD output: native LichtFeld chunks", {"none-stream"});
        ::args::Flag overwrite(parser, "overwrite", "Overwrite existing files without prompting", {'y', "overwrite"});
        ::args::Flag capabilities(parser, "capabilities", "Print stable feature identifiers, one per line, and exit", {"capabilities"});

        std::vector<std::string> args_vec(argv + 1, argv + argc);
        args_vec[0] = std::string(argv[0]) + " convert";
        parser.Prog(args_vec[0]);

        try {
            parser.ParseArgs(std::vector<std::string>(args_vec.begin() + 1, args_vec.end()));
        } catch (const ::args::Help&) {
            std::print("{}", parser.Help());
            return core_args::HelpMode{};
        } catch (const ::args::ParseError& e) {
            return std::unexpected(std::format("{}\n\n{}", e.what(), parser.Help()));
        }

        if (capabilities) {
            std::print("{}", CONVERT_CAPABILITIES);
            return core_args::HelpMode{};
        }

        if (!input) {
            return std::unexpected(std::format("Missing input path\n\n{}", parser.Help()));
        }

        std::string log_level_error;
        if (!log_level.apply(log_level_error))
            return std::unexpected(log_level_error);

        const auto convert_format = [](const std::string& value) {
            if (value == "trigsbin" || value == ".trigsbin")
                return std::optional{param::OutputFormat::TRIGSBIN};
            if (value == "asog" || value == ".asog")
                return std::optional{param::OutputFormat::ASOG};
            return (value == "licht" || value == ".licht") ? std::optional{param::OutputFormat::LICHT} : parseFormat(value);
        };
        param::ConvertParameters params;
        params.input_path = lfs::core::utf8_to_path(::args::get(input));
        params.sh_degree = sh_degree ? ::args::get(sh_degree) : -1;
        params.spz_version = spz_version ? ::args::get(spz_version) : 4;
        params.include_provenance = !no_provenance;

        if (!lfs::core::native_fs::exists(params.input_path)) {
            return std::unexpected(std::format("Input not found: {}", lfs::core::path_to_utf8(params.input_path)));
        }

        if (params.sh_degree < -1 || params.sh_degree > 3) {
            return std::unexpected("SH degree must be -1 (keep) or 0-3");
        }
        if (params.spz_version != 3 && params.spz_version != 4) {
            return std::unexpected("--spz-version must be 3 or 4");
        }

        if (output && output_flag)
            return std::unexpected("Specify output either positionally or with --output");
        if (output_flag)
            params.output_path = lfs::core::utf8_to_path(::args::get(output_flag));
        else if (output)
            params.output_path = lfs::core::utf8_to_path(::args::get(output));
        if (!sog_flags.read(params))
            return std::unexpected("Invalid SSOG LOD options");

        params.overwrite = overwrite;

        if (format) {
            if (const auto fmt = convert_format(::args::get(format))) {
                params.format = *fmt;
            } else {
                return std::unexpected(std::format("Invalid format '{}'. Use: {}", ::args::get(format), CONVERT_OUTPUT_FORMATS));
            }
        } else if (!sequence_fps && !params.output_path.empty()) {
            if (const auto fmt = convert_format(lfs::core::path_to_utf8(params.output_path.extension()))) {
                params.format = *fmt;
            } else {
                return std::unexpected(std::format("Unknown extension '{}'. Use --format", lfs::core::path_to_utf8(params.output_path.extension())));
            }
        }

        if (output_fps) {
            params.output_fps = ::args::get(output_fps);
            if ((params.format != param::OutputFormat::TRIGSBIN && params.format != param::OutputFormat::ASOG) ||
                sequence_fps || !(*params.output_fps > 0) || !std::isfinite(*params.output_fps))
                return std::unexpected("--output-fps requires animated output and a positive finite frame rate");
        }
        if (motion_tolerance)
            params.motion_tolerance = ::args::get(motion_tolerance);
        if (opacity_tolerance)
            params.opacity_tolerance = ::args::get(opacity_tolerance);
        if (sequence_fps) {
            params.sequence_fps = ::args::get(sequence_fps);
            if (!params.valid_sequence_output())
                return std::unexpected("--sequence-fps requires 1-240 FPS, PLY output and an explicit new output directory");
        } else if (auto suffix = validateOutputFormatSuffix(params.output_path, params.format)) {
            return std::unexpected(*suffix);
        }

        if (tiles) {
            const std::string& spec = ::args::get(tiles);
            const std::size_t sep = spec.find_first_of("xX");
            std::uint32_t a = 0;
            std::uint32_t b = 0;
            bool ok = sep != std::string::npos && sep > 0 && sep + 1 < spec.size();
            if (ok) {
                const auto [pa, ea] = std::from_chars(spec.data(), spec.data() + sep, a);
                const auto [pb, eb] = std::from_chars(spec.data() + sep + 1, spec.data() + spec.size(), b);
                ok = ea == std::errc{} && eb == std::errc{} &&
                     pa == spec.data() + sep && pb == spec.data() + spec.size() &&
                     a > 0 && b > 0;
            }
            if (!ok) {
                return std::unexpected(std::format("Invalid --tiles '{}'. Use AxB, e.g. 3x2", spec));
            }
            if (params.format != param::OutputFormat::RAD) {
                return std::unexpected("--tiles requires RAD output (--format rad)");
            }
            params.tiles_x = a;
            params.tiles_y = b;
        }

        if (lod_builder) {
            const std::string& name = ::args::get(lod_builder);
            if (name == "bhatt") {
                params.lod_builder = param::LodBuilder::BHATT;
            } else if (name == "octree") {
                params.lod_builder = param::LodBuilder::OCTREE;
            } else {
                return std::unexpected(std::format("Invalid --lod-builder '{}'. Use: bhatt, octree", name));
            }
            if (params.format != param::OutputFormat::RAD) {
                return std::unexpected("--lod-builder requires RAD output (--format rad)");
            }
        }

        if (rad_stream && rad_none_stream) {
            return std::unexpected("--stream and --none-stream are mutually exclusive");
        }
        if ((rad_stream || rad_none_stream) && params.format != param::OutputFormat::RAD) {
            return std::unexpected("--stream/--none-stream require RAD output (--format rad)");
        }
        params.rad_export_mode = rad_none_stream ? param::RadExportMode::NonStream
                                                 : param::RadExportMode::Stream;

        return core_args::ConvertMode{params};
    }

    constexpr const char* EVAL_HELP = R"(Usage: LichtFeld-Studio eval <model> -o <output> [options]

Scores a .licht project, .resume checkpoint or splat file without training it.
A splat file needs -d and the settings it was trained with. Evaluation and
dataset options work as in training; see the Evaluation page of the docs.

Evaluation options:
)";

    std::string evaluation_options_help() {
        std::string help;
        const auto add = [&](const std::string_view flag, const std::string_view description) {
            help += std::format("  {}\n      {}\n", flag, description);
        };
        for (const std::string_view flag : {"--eval-all", "--eval-mask", "--eval-mask-opacity", "--eval-flip", "--eval-green-infill",
                                            "--eval-space", "--eval-bit-depth", "--no-calibration-correction", "--noise-infill-mesh"})
            add(flag, lfs::core::args::optimization_cli_help(flag));
        add("--eval-mask-report", EVAL_MASK_REPORT_HELP);
        add("--no-save-eval-images", "Do not save the evaluation comparison images (default: saved)");
        return help;
    }

    std::optional<lfs::core::args::ParsedArgs> parseEvalArgs(const int argc, const char* const argv[], std::string& error) {
        const std::vector<std::string> args(argv + 2, argv + argc);
        if (args.empty() || args.front() == "-h" || args.front() == "--help") {
            std::print("{}{}", EVAL_HELP, evaluation_options_help());
            return lfs::core::args::HelpMode{};
        }
        const std::string& model = args.front();
        if (model.starts_with('-')) {
            error = "Usage: LichtFeld-Studio eval <model> -o <output> [options]";
            return std::nullopt;
        }

        const auto given = [&](const std::string_view flag) {
            return std::ranges::any_of(args, [&](const std::string& arg) {
                return arg == flag || (arg.starts_with(flag) && arg.size() > flag.size() && arg[flag.size()] == '=');
            });
        };
        for (const std::string_view flag : {"-i", "--iter", "--eval-steps", "--resume", "--init", "--train", "--start", "-v",
                                            "--view", "--export", "--save-project-at-iter", "--render-camera-path"}) {
            if (given(flag)) {
                error = std::format(
                    "eval scores the model as saved; {} does not apply (see 'LichtFeld-Studio eval --help')", flag);
                return std::nullopt;
            }
        }
        if (!given("-o") && !given("--output-path")) {
            error = "eval needs -o <output folder>";
            return std::nullopt;
        }

        const std::string extension = lfs::core::path_to_utf8(lfs::core::utf8_to_path(model).extension());
        const bool checkpoint = extension == ".licht" || extension == ".resume";
        if (!checkpoint && !given("-d") && !given("--data-path")) {
            error = "eval of a splat file needs -d <dataset>";
            return std::nullopt;
        }

        std::vector<std::string> training_args{argv[0], "--headless", checkpoint ? "--resume" : "--init", model};
        if (!given("--eval") && !given("--eval-all"))
            training_args.emplace_back("--eval");
        training_args.insert(training_args.end(), args.begin() + 1, args.end());

        std::vector<const char*> training_argv;
        training_argv.reserve(training_args.size());
        for (const auto& arg : training_args)
            training_argv.push_back(arg.c_str());
        auto params = lfs::core::args::parse_args_and_params(static_cast<int>(training_argv.size()), training_argv.data());
        if (!params) {
            error = params.error();
            return std::nullopt;
        }
        (*params)->evaluate_only = true;
        if (!checkpoint)
            (*params)->optimization.max_cap = 0;
        return lfs::core::args::TrainingMode{std::move(*params)};
    }

    std::expected<lfs::core::args::ParsedArgs, std::string> parseMesh2SplatArgs(const int argc, const char* const argv[]) {
        namespace core_args = lfs::core::args;
        namespace param = lfs::core::param;

        ::args::ArgumentParser parser(MESH2SPLAT_HELP_HEADER, MESH2SPLAT_HELP_FOOTER);
        ::args::HelpFlag help(parser, "help", "Display help menu", {'h', "help"});
        ::args::Positional<std::string> input(parser, "input", "Input mesh file or directory");
        ::args::Positional<std::string> output(parser, "output", "Output file or directory (optional)");
        ::args::ValueFlag<std::string> output_flag(parser, "path", "Output file or directory", {'o', "output"});
        ::args::ValueFlag<std::string> format(parser, "formats", "Output format(s): ply, sog, ssog, spz, html, usd, usda, usdc, rad. Use commas for multiple outputs", {'f', "format"});
        ::args::ValueFlag<int> spz_version(parser, "version", "SPZ container version: 3 (legacy gzip) or 4 (zstd, default)", {"spz-version"});
        ::args::Flag no_provenance(parser, "no-provenance", "Strip identifying metadata (export id, timestamps, training info) from outputs; a minimal build stamp is always embedded", {"no-provenance"});
        ::args::ValueFlag<int> resolution(parser, "pixels", "Mesh2Splat raster resolution target (default: 1024)", {"resolution"});
        ::args::ValueFlag<float> sigma(parser, "scale", "Gaussian scale sigma (default: 0.65)", {"sigma"});
        SogFlags sog_flags(parser);
        LogLevelFlag log_level(parser);
        ::args::Flag overwrite(parser, "overwrite", "Overwrite existing files without prompting", {'y', "overwrite"});

        std::vector<std::string> args_vec(argv + 1, argv + argc);
        args_vec[0] = std::string(argv[0]) + " mesh2splat";
        parser.Prog(args_vec[0]);

        try {
            parser.ParseArgs(std::vector<std::string>(args_vec.begin() + 1, args_vec.end()));
        } catch (const ::args::Help&) {
            std::print("{}", parser.Help());
            return core_args::HelpMode{};
        } catch (const ::args::ParseError& e) {
            return std::unexpected(std::format("{}\n\n{}", e.what(), parser.Help()));
        }

        if (!input) {
            return std::unexpected(std::format("Missing input mesh path\n\n{}", parser.Help()));
        }
        if (output && output_flag) {
            return std::unexpected("Use either positional output or --output, not both");
        }

        std::string log_level_error;
        if (!log_level.apply(log_level_error))
            return std::unexpected(log_level_error);

        param::Mesh2SplatParameters params;
        params.input_path = lfs::core::utf8_to_path(::args::get(input));
        params.spz_version = spz_version ? ::args::get(spz_version) : 4;
        params.include_provenance = !no_provenance;

        if (!lfs::core::native_fs::exists(params.input_path)) {
            return std::unexpected(std::format("Input not found: {}", lfs::core::path_to_utf8(params.input_path)));
        }
        if (params.spz_version != 3 && params.spz_version != 4) {
            return std::unexpected("--spz-version must be 3 or 4");
        }

        if (output_flag) {
            params.output_path = lfs::core::utf8_to_path(::args::get(output_flag));
        } else if (output) {
            params.output_path = lfs::core::utf8_to_path(::args::get(output));
        }
        if (resolution)
            params.options.resolution_target = ::args::get(resolution);
        if (sigma)
            params.options.sigma = ::args::get(sigma);
        if (!sog_flags.read(params))
            return std::unexpected("Invalid SSOG LOD options");

        params.overwrite = overwrite;

        if (params.options.resolution_target < lfs::core::Mesh2SplatOptions::kMinResolution) {
            return std::unexpected(std::format("Mesh2Splat resolution must be at least {}", lfs::core::Mesh2SplatOptions::kMinResolution));
        }
        if (params.options.sigma <= 0.0f) {
            return std::unexpected("Mesh2Splat sigma must be positive");
        }

        if (format) {
            auto formats = parseFormatList(::args::get(format));
            if (!formats)
                return std::unexpected(formats.error());
            params.formats = std::move(*formats);
            params.format = params.formats.front();
        } else if (!params.output_path.empty()) {
            if (const auto fmt = parseFormat(lfs::core::path_to_utf8(params.output_path.extension()))) {
                params.format = *fmt;
                params.formats = {*fmt};
            } else if (!params.output_path.extension().empty() && !lfs::core::native_fs::is_directory(params.output_path)) {
                return std::unexpected(std::format("Unknown extension '{}'. Use --format", params.output_path.extension().string()));
            }
        }

        if (params.formats.size() == 1) {
            if (auto suffix =
                    validateOutputFormatSuffix(params.output_path, params.format)) {
                return std::unexpected(*suffix);
            }
        }

        return core_args::Mesh2SplatMode{params};
    }

    constexpr const char* COMPARE_HELP_HEADER =
        "LichtFeld Studio - Score test images against reference images (PSNR, SSIM, LPIPS, optionally FLIP)\n";
    constexpr const char* COMPARE_HELP_FOOTER =
        "\n"
        "Reference and test are each an image, a folder of images, or a COLMAP dataset folder (images/ and sparse/).\n"
        "Images are paired by file name without extension, so renders saved as PNG match EXR or JPEG references.\n"
        "Cameras come from the reference dataset or --colmap; masks other than masks: need them.\n"
        "masks:<folder> looks up each reference image's mask at its relative path in the folder, else by file name;\n"
        "a mask may be .png, .jpg, .jpeg, .mask.png or use the image's own extension.\n"
        "A test dataset's cameras tell whether it was rendered in the reference lens or undistorted.\n"
        "--eval-space picks where both are compared: in the reference lens or on its undistorted grid.\n"
        "Results go to the output folder as compare.json (settings, means and each image's scores) and compare_report.txt.\n"
        "\n"
        "EXAMPLES:\n"
        "lichtfeld-studio compare plates/ renders/ -o scores\n"
        "lichtfeld-studio compare gt_dataset/ render_dataset/ --eval-mask mesh:hero.obj --eval-flip --save-images\n"
        "lichtfeld-studio compare gt_dataset/ render_dataset/ --eval-mask splat:init.ply --eval-space undistorted\n"
        "lichtfeld-studio compare plates/ renders/ --colmap sparse/0 --eval-mask masks:mattes/ --undistort\n";

    lfs::Result<lfs::core::args::ParsedArgs> parseCompareArgs(const int argc, const char* const argv[]) {
        namespace core_args = lfs::core::args;
        namespace param = lfs::core::param;
        const auto invalid = [](std::string message) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Core,
                .user_message = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        };

        ::args::ArgumentParser parser(COMPARE_HELP_HEADER, COMPARE_HELP_FOOTER);
        ::args::HelpFlag help(parser, "help", "Display help menu", {'h', "help"});
        ::args::Positional<std::string> reference(parser, "reference", "Reference image, folder or COLMAP dataset");
        ::args::Positional<std::string> test(parser, "test", "Test image, folder or COLMAP dataset");
        ::args::ValueFlag<std::string> output(parser, "path", "Output folder (default: <test>_compare next to the test images)", {'o', "output"});
        ::args::ValueFlag<std::string> colmap(parser, "path", "COLMAP sparse model with the reference cameras, when the reference is a plain folder", {"colmap"});
        ::args::ValueFlag<std::string> eval_mask(parser, "masks:<folder>|mesh:<file>|bbox:x0,y0,z0,x1,y1,z1|points:<file>|splat:<file>", "Score only the selected pixels; all but masks: need cameras", {"eval-mask"});
        ::args::ValueFlag<float> eval_mask_opacity(parser, "opacity", lfs::core::args::optimization_cli_help("--eval-mask-opacity"), {"eval-mask-opacity"});
        ::args::ValueFlag<std::string> eval_mask_report(parser, "sets", std::string(EVAL_MASK_REPORT_HELP), {"eval-mask-report"});
        ::args::Flag undistort(parser, "undistort", "Test images without cameras of their own were rendered with the undistorted reference cameras", {"undistort"});
        ::args::MapFlag<std::string, param::EvalSpace> eval_space(parser, "eval_space", "Compare in the reference lens (distorted, default) or on its undistorted pinhole grid (undistorted)", {"eval-space"}, EVAL_SPACES);
        ::args::MapFlag<std::string, param::EvalBitDepth> eval_bit_depth(parser, "eval_bit_depth", lfs::core::args::optimization_cli_help("--eval-bit-depth"), {"eval-bit-depth"}, EVAL_BIT_DEPTHS);
        ::args::Flag eval_flip(parser, "eval_flip", lfs::core::args::optimization_cli_help("--eval-flip"), {"eval-flip"});
        ::args::Flag save_images(parser, "save_images", "Save reference and test side by side (three rows with a mask), and FLIP error maps with --eval-flip", {"save-images"});
        ::args::Flag no_download(parser, "no_download", "Do not download the LPIPS weights", {"no-download"});
        LogLevelFlag log_level(parser);

        std::vector<std::string> args_vec(argv + 1, argv + argc);
        args_vec[0] = std::string(argv[0]) + " compare";
        parser.Prog(args_vec[0]);

        try {
            parser.ParseArgs(std::vector<std::string>(args_vec.begin() + 1, args_vec.end()));
        } catch (const ::args::Help&) {
            std::print("{}", parser.Help());
            return core_args::HelpMode{};
        } catch (const ::args::ParseError& e) {
            return invalid(std::format("{}\n\n{}", e.what(), parser.Help()));
        }
        if (!reference || !test)
            return invalid(std::format("compare needs a reference and a test path\n\n{}", parser.Help()));
        if (std::string log_level_error; !log_level.apply(log_level_error))
            return invalid(std::move(log_level_error));

        param::CompareParameters params;
        params.reference_path = lfs::core::utf8_to_path(::args::get(reference));
        params.test_path = lfs::core::utf8_to_path(::args::get(test));
        for (const auto& path : {params.reference_path, params.test_path}) {
            if (!lfs::core::native_fs::exists(path))
                return invalid(std::format("Not found: {}", lfs::core::path_to_utf8(path)));
        }
        if (lfs::core::native_fs::is_directory(params.reference_path) != lfs::core::native_fs::is_directory(params.test_path))
            return invalid("compare needs two images or two folders");
        if (output) {
            params.output_path = lfs::core::utf8_to_path(::args::get(output));
        } else {
            std::error_code resolve_error;
            const auto test_path = lfs::core::native_fs::weakly_canonical(params.test_path, resolve_error);
            if (resolve_error)
                return invalid(std::format("Cannot resolve {}: {}", lfs::core::path_to_utf8(params.test_path),
                                           resolve_error.message()));
            params.output_path = test_path.parent_path() / (lfs::core::path_to_utf8(test_path.stem()) + "_compare");
        }
        if (colmap) {
            params.colmap_path = lfs::core::utf8_to_path(::args::get(colmap));
            if (!lfs::core::native_fs::is_directory(params.colmap_path))
                return invalid(std::format("COLMAP model not found: {}", ::args::get(colmap)));
        }
        if (eval_mask) {
            const auto spec = ::args::get(eval_mask);
            if (param::is_eval_mask_cropbox(spec) || param::is_eval_mask_depth(spec) ||
                (param::is_eval_mask_points(spec) && !param::eval_mask_points_file(spec)))
                return invalid("compare cannot use crop box, depth or initial point masks: they need a trained model");
            auto parsed = parse_eval_mask(spec);
            if (!parsed)
                return parsed.error();
            params.evaluation.eval_mask = std::move(*parsed);
        }
        auto& evaluation = params.evaluation;
        evaluation.enable_eval = true;
        if (eval_mask_opacity)
            evaluation.eval_mask_opacity = ::args::get(eval_mask_opacity);
        if (eval_mask_report) {
            if (!eval_mask)
                return invalid("--eval-mask-report needs --eval-mask");
            auto report = parse_eval_mask_report(::args::get(eval_mask_report));
            if (!report)
                return report.error();
            evaluation.eval_mask_report = std::move(*report);
        }
        evaluation.undistort = undistort;
        if (eval_space)
            evaluation.eval_space = ::args::get(eval_space);
        if (eval_bit_depth)
            evaluation.eval_bit_depth = ::args::get(eval_bit_depth);
        evaluation.eval_flip = eval_flip;
        evaluation.enable_save_eval_images = save_images;
        if (const auto error = evaluation.validate(); !error.empty())
            return invalid(error);
        params.no_download = no_download;
        return core_args::CompareMode{std::move(params)};
    }

    std::expected<lfs::core::args::ParsedArgs, std::string> parseVideoMaskArgs(const int argc, const char* const argv[]) {
        namespace core_args = lfs::core::args;
        ::args::ArgumentParser parser("LichtFeld Studio - SAM2 video masking\n",
                                      "Input is a video file or a dataset root containing images/. Masks contain 0 for ignored pixels and 255 for retained pixels.\n"
                                      "Examples:\n  LichtFeld-Studio mask-video clip.mp4 --output dataset --fps 1\n"
                                      "  LichtFeld-Studio mask-video dataset --seed 0.5,0.8 --seed-frame 0\n");
        ::args::HelpFlag help(parser, "help", "Display help menu", {'h', "help"});
        ::args::Positional<std::string> input(parser, "input", "Video file or dataset root");
        ::args::ValueFlag<std::string> output(parser, "folder", "Output dataset root (required for video input)", {'o', "output"});
        ::args::ValueFlag<std::string> model(parser, "file", "Local SAM2.1 video .lfw weights", {"model"});
        ::args::ValueFlag<double> fps(parser, "fps", "Extracted frames per second (default: 1)", {"fps"});
        ::args::ValueFlag<double> start(parser, "seconds", "Video trim start", {"start"});
        ::args::ValueFlag<double> end(parser, "seconds", "Video trim end", {"end"});
        ::args::ValueFlagList<std::string> seed(parser, "x,y[,label]", "Normalized operator seed; repeat for multiple points, label 1 or 0", {"seed"});
        ::args::ValueFlag<int> seed_frame(parser, "index", "Zero-based extracted frame for seed (default: 0)", {"seed-frame"});
        ::args::ValueFlag<std::string> box(parser, "x0,y0,x1,y1", "Normalized operator seed box", {"seed-box"});
        ::args::ValueFlag<std::string> circle(parser, "cx,cy,rx,ry", "Normalized fisheye image circle", {"circle"});
        ::args::Flag fisheye(parser, "fisheye", "Use a centered image circle with radii 0.5", {"fisheye"});
        ::args::Flag recenter(parser, "recenter", "Recenter the operator in a fisheye view", {"recenter"});
        ::args::ValueFlag<float> fisheye_fov(parser, "degrees", "Fisheye field of view (default: 200)", {"fisheye-fov"});
        ::args::ValueFlag<float> view_fov(parser, "degrees", "Recentered field of view (default: 160)", {"view-fov"});
        ::args::ValueFlag<int> dilation(parser, "pixels", "Mask dilation radius (default: 12)", {"dilation"});
        ::args::Flag require_operator(parser, "require-operator", "Fail when no operator can be localized", {"require-operator"});
        ::args::Flag overwrite(parser, "overwrite", "Replace existing generated masks and extracted frames", {'y', "overwrite"});
        ::args::Flag no_download(parser, "no-download", "Require cached or local weights", {"no-download"});
        ::args::Flag download_only(parser, "download-only", "Download/verify weights and exit", {"download-only"});
        parser.Prog(std::string(argv[0]) + " mask-video");
        try {
            parser.ParseArgs(std::vector<std::string>(argv + 2, argv + argc));
        } catch (const ::args::Help&) {
            std::print("{}", parser.Help());
            return core_args::HelpMode{};
        } catch (const ::args::ParseError& e) {
            return std::unexpected(std::format("{}\n\n{}", e.what(), parser.Help()));
        }
        lfs::core::param::VideoMaskParameters params;
        if (input)
            params.input_path = lfs::core::utf8_to_path(::args::get(input));
        if (output)
            params.output_path = lfs::core::utf8_to_path(::args::get(output));
        if (model)
            params.model_path = lfs::core::utf8_to_path(::args::get(model));
        if (fps)
            params.fps = ::args::get(fps);
        if (start)
            params.start_time = ::args::get(start);
        if (end)
            params.end_time = ::args::get(end);
        if (seed_frame)
            params.seed_frame = ::args::get(seed_frame);
        if (fisheye_fov)
            params.fisheye_fov = ::args::get(fisheye_fov);
        if (view_fov)
            params.view_fov = ::args::get(view_fov);
        if (dilation)
            params.dilation = ::args::get(dilation);
        params.recenter = recenter;
        params.require_operator = require_operator;
        params.overwrite = overwrite;
        params.no_download = no_download;
        params.download_only = download_only;
        if (fisheye)
            params.circle = {0.5, 0.5, 0.5, 0.5};
        const auto numbers = [](std::string text) {
            std::vector<double> values;
            std::replace(text.begin(), text.end(), ',', ' ');
            std::istringstream stream(text);
            double value;
            while (stream >> value)
                values.push_back(value);
            if (!stream.eof())
                values.clear();
            return values;
        };
        for (const auto& point : ::args::get(seed)) {
            const auto v = numbers(point);
            if ((v.size() != 2 && v.size() != 3) || !(v[0] >= 0 && v[0] <= 1 && v[1] >= 0 && v[1] <= 1) ||
                (v.size() == 3 && v[2] != 0 && v[2] != 1))
                return std::unexpected("--seed expects normalized x,y and optional label 0 or 1");
            params.points.push_back({float(v[0]), float(v[1]), v.size() == 3 ? float(v[2]) : 1.0f});
        }
        if (box) {
            const auto v = numbers(::args::get(box));
            if (v.size() != 4 || !(v[0] >= 0 && v[1] >= 0 && v[2] <= 1 && v[3] <= 1 && v[0] < v[2] && v[1] < v[3]))
                return std::unexpected("--seed-box expects normalized x0,y0,x1,y1 bounds");
            params.box = {float(v[0]), float(v[1]), float(v[2]), float(v[3])};
            if (params.points.empty())
                params.points.push_back({float((v[0] + v[2]) / 2), float((v[1] + v[3]) / 2), 1});
        }
        if (circle) {
            const auto v = numbers(::args::get(circle));
            if (v.size() != 4 || !std::ranges::all_of(v, [](double x) { return std::isfinite(x); }) ||
                !(v[2] > 0 && v[3] > 0))
                return std::unexpected("--circle expects finite cx,cy and positive rx,ry");
            std::copy_n(v.begin(), 4, params.circle.begin());
        }
        if (!(params.fps > 0 && params.fps <= 1000) || !std::isfinite(params.start_time) || params.start_time < 0 ||
            !std::isfinite(params.end_time) || (params.end_time != -1 && params.end_time <= params.start_time))
            return std::unexpected("Invalid frame rate or trim range");
        if (params.seed_frame < 0 || params.dilation < 0 || params.dilation > 128 ||
            !(params.fisheye_fov > 0 && params.fisheye_fov < 360 && params.view_fov > 0 && params.view_fov < 360))
            return std::unexpected("Invalid seed frame, dilation or field of view");
        if (params.recenter && params.circle[2] <= 0)
            return std::unexpected("--recenter requires --fisheye or --circle");
        if (!params.download_only && params.input_path.empty())
            return std::unexpected(std::format("Missing video or dataset path\n\n{}", parser.Help()));
        return core_args::VideoMaskMode{std::move(params)};
    }

    std::expected<lfs::core::args::ParsedArgs, std::string> parsePreprocessArgs(const int argc, const char* const argv[]) {
        namespace core_args = lfs::core::args;
        namespace param = lfs::core::param;

        ::args::ArgumentParser parser(PREPROCESS_HELP_HEADER, PREPROCESS_HELP_FOOTER);
        ::args::HelpFlag help(parser, "help", "Display help menu", {'h', "help"});
        ::args::Positional<std::string> input(parser, "dataset", "Dataset root containing the images folder");
        ::args::MapFlag<std::string, param::PreprocessOutputMode> mode(parser, "mode",
                                                                       "Output mode: depth, normals, both (default: both)",
                                                                       {"mode"},
                                                                       std::unordered_map<std::string, param::PreprocessOutputMode>{
                                                                           {"depth", param::PreprocessOutputMode::Depth},
                                                                           {"normal", param::PreprocessOutputMode::Normals},
                                                                           {"normals", param::PreprocessOutputMode::Normals},
                                                                           {"both", param::PreprocessOutputMode::Both}});
        ::args::ValueFlag<std::string> images(parser, "folder", "Images subfolder (default: images)", {"images"});
        ::args::ValueFlag<std::string> model(parser, "path", "Local .lfw model path; skips default cache download", {"model"});
        ::args::MapFlag<std::string, param::InferenceBackend> backend(
            parser, "backend",
            "Inference backend: native (default; auto is an alias)",
            {"inference-backend"},
            std::unordered_map<std::string, param::InferenceBackend>{
                {"auto", param::InferenceBackend::Native},
                {"native", param::InferenceBackend::Native}});
        ::args::ValueFlag<int> max_side(parser, "pixels", "Inference longest side, rounded to /14 (default: 518; 0 disables resize)", {"max-side"});
        ::args::ValueFlag<std::int64_t> num_tokens(parser, "tokens", "DA3 dynamic-token input when present (default: 972)", {"num-tokens"});
        ::args::ValueFlag<int> threads(parser, "count", "Host worker threads for image load/encode (default: all available cores)", {"threads"});
        ::args::ValueFlag<int> png_compression(parser, "level", "PNG compression level 0-9 (default: 1; 0 is fastest/largest)", {"png-compression"});
        ::args::ValueFlag<int> bit_depth(parser, "bits", "Output PNG bit depth, 8 or 16 (default: 16; 8-bit depth priors quantize visibly)", {"bit-depth"});
        ::args::Flag overwrite(parser, "overwrite", "Overwrite existing depth/normal files", {'y', "overwrite"});
        ::args::Flag no_download(parser, "no-download", "Fail if the default model is not already cached", {"no-download"});
        ::args::Flag download_only(parser, "download-only", "Download/verify the default model and exit", {"download-only"});

        std::vector<std::string> args_vec(argv + 1, argv + argc);
        args_vec[0] = std::string(argv[0]) + " preprocess";
        parser.Prog(args_vec[0]);

        try {
            parser.ParseArgs(std::vector<std::string>(args_vec.begin() + 1, args_vec.end()));
        } catch (const ::args::Help&) {
            std::print("{}", parser.Help());
            return core_args::HelpMode{};
        } catch (const ::args::ParseError& e) {
            return std::unexpected(std::format("{}\n\n{}", e.what(), parser.Help()));
        }

        param::PreprocessParameters params;
        if (input) {
            params.dataset_path = lfs::core::utf8_to_path(::args::get(input));
        }
        if (images) {
            params.images_folder = ::args::get(images);
        }
        if (model) {
            params.model_path = lfs::core::utf8_to_path(::args::get(model));
        }
        if (backend) {
            params.inference_backend = ::args::get(backend);
        }
        if (mode) {
            params.mode = ::args::get(mode);
        }
        if (max_side) {
            params.max_side = ::args::get(max_side);
        }
        if (num_tokens) {
            params.num_tokens = ::args::get(num_tokens);
        }
        if (threads) {
            params.threads = ::args::get(threads);
        }
        if (png_compression) {
            params.png_compression = ::args::get(png_compression);
        }
        if (bit_depth) {
            params.bit_depth = ::args::get(bit_depth);
        }
        params.overwrite = overwrite;
        params.no_download = no_download;
        params.download_only = download_only;

        if (!params.download_only) {
            if (params.dataset_path.empty()) {
                return std::unexpected(std::format("Missing dataset path\n\n{}", parser.Help()));
            }
            if (!lfs::core::native_fs::exists(params.dataset_path)) {
                return std::unexpected(std::format("Dataset not found: {}", lfs::core::path_to_utf8(params.dataset_path)));
            }
            if (!lfs::core::native_fs::is_directory(params.dataset_path)) {
                return std::unexpected(std::format("Expected dataset directory: {}", lfs::core::path_to_utf8(params.dataset_path)));
            }
        }
        if (params.max_side < 0) {
            return std::unexpected("--max-side must be 0 or greater");
        }
        if (params.num_tokens <= 0) {
            return std::unexpected("--num-tokens must be greater than 0");
        }
        if (params.threads < 0) {
            return std::unexpected("--threads must be 0 or greater");
        }
        if (params.png_compression < 0 || params.png_compression > 9) {
            return std::unexpected("--png-compression must be between 0 and 9");
        }
        if (params.bit_depth != 8 && params.bit_depth != 16) {
            return std::unexpected("--bit-depth must be 8 or 16");
        }
        if (!params.model_path.empty() && !lfs::core::native_fs::exists(params.model_path)) {
            return std::unexpected(std::format("Model not found: {}", lfs::core::path_to_utf8(params.model_path)));
        }

        return core_args::PreprocessMode{params};
    }

    std::optional<lfs::core::args::ParsedArgs> parseLichtArgs(
        const int argc, const char* const argv[], std::string& error) {
        namespace core_args = lfs::core::args;
        using Action = core_args::LichtMode::Action;
        constexpr std::string_view usage =
            "Usage: LichtFeld-Studio licht <project.licht> --embed [dataset]\n"
            "       LichtFeld-Studio licht <project.licht> --checkpoints\n"
            "       LichtFeld-Studio licht <project.licht> --prune-checkpoints [--keep N]\n"
            "       LichtFeld-Studio licht <project.licht> --remove-checkpoints <iteration>[,<iteration>...]\n"
            "       LichtFeld-Studio licht --help\n"
            "\n"
            "  --embed [dataset]        Embed the referenced dataset, or the given dataset folder.\n"
            "  --checkpoints            List the training checkpoints stored in the project.\n"
            "  --prune-checkpoints      Remove every checkpoint except the one training resumes from;\n"
            "                           --keep N also keeps the N newest other checkpoints.\n"
            "  --remove-checkpoints     Remove the checkpoints saved at these iterations.\n";
        const auto invalid = [&](const std::string_view detail) {
            error = std::format("{}\n{}", detail, usage);
            return std::optional<core_args::ParsedArgs>{};
        };
        if (argc == 3 && (std::string_view(argv[2]) == "--help" ||
                          std::string_view(argv[2]) == "-h")) {
            std::print("{}", usage);
            return core_args::ParsedArgs{core_args::HelpMode{}};
        }
        if (argc < 3 || std::string_view(argv[2]) == "--help") {
            return invalid("Missing .licht project path.");
        }
        if (argc < 4) {
            return invalid("Missing licht action.");
        }
        const std::string_view action = argv[3];
        const auto max_arguments = action == "--embed" || action == "--remove-checkpoints" ? 5
                                   : action == "--prune-checkpoints"                       ? 6
                                                                                           : 4;
        if (argc > max_arguments) {
            return invalid("Unexpected argument: " + std::string(argv[max_arguments]));
        }
        const auto project = lfs::core::utf8_to_path(argv[2]);
        if (project.extension() != ".licht") {
            return invalid("The project path must have a .licht extension.");
        }
        if (!lfs::core::native_fs::is_regular_file(project)) {
            return invalid("The .licht project file could not be found.");
        }
        core_args::LichtMode mode{.project_path = project};
        if (action == "--embed") {
            if (argc == 5) {
                if (std::string_view(argv[4]).starts_with('-')) {
                    return invalid(std::format("Unknown licht argument: {}", argv[4]));
                }
                auto override_path = lfs::core::utf8_to_path(argv[4]);
                if (override_path.is_relative()) {
                    override_path = lfs::core::native_fs::current_path() / override_path;
                }
                mode.dataset_path = override_path.lexically_normal();
            }
        } else if (action == "--checkpoints") {
            mode.action = Action::LIST_CHECKPOINTS;
        } else if (action == "--prune-checkpoints") {
            mode.action = Action::PRUNE_CHECKPOINTS;
            if (argc > 4) {
                if (std::string_view(argv[4]) != "--keep") {
                    return invalid(std::format("Unknown licht argument: {}", argv[4]));
                }
                const std::string_view count = argc == 6 ? argv[5] : "";
                const auto [end, parse_error] = std::from_chars(
                    count.data(), count.data() + count.size(), mode.keep_checkpoints);
                if (count.empty() || parse_error != std::errc{} || end != count.data() + count.size()) {
                    return invalid("--keep needs a checkpoint count, e.g. --keep 2.");
                }
            }
        } else if (action == "--remove-checkpoints") {
            mode.action = Action::REMOVE_CHECKPOINTS;
            std::string_view rest = argc == 5 ? argv[4] : "";
            while (true) {
                const auto comma = rest.find(',');
                const auto token = rest.substr(0, comma);
                std::int32_t iteration = 0;
                const auto [end, parse_error] = std::from_chars(
                    token.data(), token.data() + token.size(), iteration);
                if (token.empty() || parse_error != std::errc{} ||
                    end != token.data() + token.size() || iteration < 0) {
                    return invalid("--remove-checkpoints needs checkpoint iterations, e.g. 7000,15000.");
                }
                mode.checkpoint_iterations.push_back(iteration);
                if (comma == std::string_view::npos)
                    break;
                rest.remove_prefix(comma + 1);
            }
            std::ranges::sort(mode.checkpoint_iterations);
            const auto duplicates = std::ranges::unique(mode.checkpoint_iterations);
            mode.checkpoint_iterations.erase(duplicates.begin(), duplicates.end());
        } else {
            return invalid(std::format("Unknown licht argument: {}", action));
        }
        return core_args::ParsedArgs{std::move(mode)};
    }

    std::optional<lfs::core::args::ParsedArgs> parseBatchTrainArgs(
        const int argc, const char* const argv[], std::string& error) {
        namespace core_args = lfs::core::args;
        namespace param = lfs::core::param;

        constexpr const char* BATCH_TRAIN_HELP_HEADER =
            "LichtFeld Studio - Batch Training\n"
            "Sequentially train Gaussian Splatting models on multiple datasets with isolated CUDA\n"
            "processes, live progress monitoring, failure resilience, and comprehensive reporting.\n";

        constexpr const char* BATCH_TRAIN_HELP_FOOTER =
            "\nEXAMPLES:\n"
            "  # Train all dataset subdirectories found in ./datasets:\n"
            "  lichtfeld-studio batch-train ./datasets/ -o ./outputs/ --strategy mrnf --iter 30000\n\n"
            "  # Train specific datasets:\n"
            "  lichtfeld-studio batch-train scene1/ scene2/ scene3/ -o ./outputs/\n\n"
            "  # Train recursively scanning for datasets:\n"
            "  lichtfeld-studio batch-train ./datasets/ -o ./outputs/ --recursive\n\n"
            "  # Train from a JSON batch manifest with per-scene overrides:\n"
            "  lichtfeld-studio batch-train --manifest batch_manifest.json\n\n"
            "  # Preview the resolved job queue without running (dry run):\n"
            "  lichtfeld-studio batch-train ./datasets/ -o ./outputs/ --dry-run\n\n"
            "  # Stop immediately if any dataset fails (default is to continue):\n"
            "  lichtfeld-studio batch-train ./datasets/ -o ./outputs/ --stop-on-failure\n\n"
            "Every other option is a training option (see LichtFeld-Studio --help) and is passed to\n"
            "each job. -d/--data-path adds a dataset and -o/--output-path sets the output root.\n";

        ::args::ArgumentParser parser(BATCH_TRAIN_HELP_HEADER, BATCH_TRAIN_HELP_FOOTER);
        ::args::HelpFlag help(parser, "help", "Display help menu", {'h', "help"});
        ::args::PositionalList<std::string> inputs(parser, "inputs", "Dataset directories, parent directory to scan, or JSON batch manifest");
        ::args::ValueFlag<std::string> output_dir(parser, "path", "Base output directory for trained models and exports", {'o', "output", "output-dir", "output-path"});
        ::args::ValueFlag<std::string> manifest(parser, "path", "Batch manifest JSON file", {"manifest"});
        ::args::Flag recursive(parser, "recursive", "Scan input directory recursively for datasets", {"recursive"});
        ::args::Flag stop_on_failure(parser, "stop-on-failure", "Stop batch execution immediately if any dataset fails (default: continue)", {"stop-on-failure", "fail-fast"});
        ::args::Flag dry_run(parser, "dry-run", "Validate and print the resolved batch queue without running training", {"dry-run"});
        ::args::ValueFlag<int> timeout(parser, "minutes", "Timeout per training job in minutes (default: 0 = disabled)", {"timeout"});
        ::args::ValueFlag<std::string> summary_path(parser, "path", "Custom path for the batch JSON summary file", {"summary"});
        ::args::ValueFlag<std::string> report_path(parser, "path", "Custom path for the batch text report file", {"report"});
        LogLevelFlag log_level(parser);

        std::vector<std::string> batch_args;
        std::vector<std::string> shared_training_args;
        batch_args.push_back(std::string(argv[0]) + " batch-train");

        // Only batch-train's own options stay here, so every training option reaches the jobs.
        static constexpr std::string_view batch_switches[] = {"-h", "--help", "--recursive", "--stop-on-failure", "--fail-fast", "--dry-run"};
        static constexpr std::string_view batch_values[] = {"-o", "--output", "--output-dir", "--output-path", "--manifest",
                                                            "--timeout", "--summary", "--report", "--log-level"};
        const auto is_one_of = [](const auto& names, const std::string_view name) {
            return std::ranges::find(names, name) != std::end(names);
        };
        bool after_double_dash = false;
        int manifest_count = 0;
        for (int i = 2; i < argc; ++i) {
            const std::string_view arg = argv[i];
            const auto* flag = core_args::training_flag(arg);
            const std::string_view name = flag ? std::string_view(flag->name) : arg.substr(0, arg.find('='));
            const bool joined = name != arg;
            if (after_double_dash) {
                shared_training_args.emplace_back(arg);
            } else if (arg == "--") {
                after_double_dash = true;
            } else if (is_one_of(batch_switches, arg) || !arg.starts_with('-')) {
                batch_args.emplace_back(arg);
            } else if (name == "-d" || name == "--data-path") {
                if (joined)
                    batch_args.emplace_back(arg.substr(name.size() + (arg[name.size()] == '=' ? 1 : 0)));
                else if (i + 1 < argc)
                    batch_args.emplace_back(argv[++i]);
                else {
                    error = "Missing value for batch input option";
                    return std::nullopt;
                }
            } else if (is_one_of(batch_values, name)) {
                if (name == "--manifest")
                    ++manifest_count;
                const auto first = batch_args.size();
                batch_args.emplace_back(arg);
                if (!joined && i + 1 < argc)
                    batch_args.emplace_back(argv[++i]);
                if (name == "--log-level")
                    shared_training_args.insert(shared_training_args.end(), batch_args.begin() + first, batch_args.end());
            } else {
                shared_training_args.emplace_back(arg);
                // Known flags own their value even when it looks like another option.
                if (!joined && i + 1 < argc &&
                    (flag ? flag->takes_value : argv[i + 1][0] != '-'))
                    shared_training_args.emplace_back(argv[++i]);
            }
        }

        parser.Prog(batch_args[0]);
        try {
            parser.ParseArgs(std::vector<std::string>(batch_args.begin() + 1, batch_args.end()));
        } catch (const ::args::Help&) {
            std::print("{}", parser.Help());
            return core_args::HelpMode{};
        } catch (const ::args::ParseError& e) {
            error = std::format("{}\n\n{}", e.what(), parser.Help());
            return std::nullopt;
        }

        std::string log_level_error;
        if (!log_level.apply(log_level_error)) {
            error = std::move(log_level_error);
            return std::nullopt;
        }

        param::BatchTrainingParameters params;
        std::filesystem::path manifest_path;
        if (manifest)
            manifest_path = lfs::core::utf8_to_path(::args::get(manifest));
        std::vector<std::filesystem::path> input_paths;
        for (const auto& in_str : ::args::get(inputs)) {
            auto input = lfs::core::utf8_to_path(in_str);
            if (input.extension() == ".json") {
                ++manifest_count;
                manifest_path = std::move(input);
            } else {
                input_paths.push_back(std::move(input));
            }
        }
        if (manifest_count > 1) {
            error = "Only one batch manifest is allowed (positional or --manifest)";
            return std::nullopt;
        }
        if (manifest_count == 1) {
            auto loaded = param::read_batch_training_parameters_from_json(manifest_path);
            if (!loaded) {
                error = std::format("Error reading batch manifest: {} {}", loaded.error().user_message(), loaded.error().detail());
                return std::nullopt;
            }
            params = std::move(*loaded);
        }
        params.input_paths = std::move(input_paths);

        if (output_dir) {
            params.output_dir = lfs::core::utf8_to_path(::args::get(output_dir));
        }

        if (recursive) {
            params.recursive = true;
        }

        if (stop_on_failure) {
            params.continue_on_failure = false;
        }

        if (dry_run) {
            params.dry_run = true;
        }

        if (timeout) {
            params.timeout_minutes = ::args::get(timeout);
            if (params.timeout_minutes < 0) {
                error = "Batch timeout must be nonnegative";
                return std::nullopt;
            }
        }

        if (summary_path) {
            params.summary_file = lfs::core::utf8_to_path(::args::get(summary_path));
        }

        if (report_path) {
            params.report_file = lfs::core::utf8_to_path(::args::get(report_path));
        }

        for (auto&& a : shared_training_args) {
            params.shared_args.push_back(std::move(a));
        }

        if (params.input_paths.empty() && params.jobs.empty() && params.config_file.empty()) {
            error = std::format("Missing input datasets or batch config\n\n{}", parser.Help());
            return std::nullopt;
        }

        return core_args::BatchTrainingMode{std::move(params)};
    }
} // namespace

std::expected<lfs::core::args::ParsedArgs, std::string>
lfs::core::args::parse_args(const int argc, const char* const argv[]) {
    if (argc >= 2) {
        const std::string_view arg1 = argv[1];

        if (arg1 == "-V" || arg1 == "--version") {
            return VersionMode{};
        }

        if (arg1 == "--warmup") {
            return WarmupMode{};
        }

        if (arg1 == "voxelize") {
            ::args::ArgumentParser parser("Generate a .voxel.json/.voxel.bin collision pair, a collision mesh (.obj) or a Voxel Schematic (.schem).",
                                          "Scene-unit distances, squared scene-unit areas. Use --auto for roughly 360 blocks across a schematic.");
            parser.Prog(std::string(argv[0]) + " voxelize");
            ::args::HelpFlag help(parser, "help", "Display help", {'h', "help"});
            ::args::Positional<std::string> input(parser, "input", "Gaussian splat file or SOG/SSOG folder");
            ::args::Positional<std::string> output(parser, "output", "Output .voxel.json, .obj or .schem");
            ::args::ValueFlag<std::string> out(parser, "path", "Output .voxel.json, .obj or .schem", {'o', "output"});
            VoxelizeMode mode;
            ::args::ValueFlag<std::string> crop(parser, "bounds", "Schematic bounds in source axes xmin,ymin,zmin,xmax,ymax,zmax", {"crop"});
            ::args::Flag white(parser, "white", "Discard weak, unsupported bright haze while retaining solid white surfaces", {"reject-white"});
            ::args::Flag largest(parser, "largest", "Keep only the largest connected surface", {"largest-component"});
            ::args::ValueFlag<float> size(parser, "size", "Cell edge (0.05 for collision, 0.25 for schematic)", {"voxel-size"}, mode.settings.voxel_size);
            ::args::ValueFlag<float> opacity(parser, "opacity", "Accumulated opacity threshold [0,1)", {"voxel-opacity"}, mode.settings.opacity);
            ::args::ValueFlag<float> area(parser, "area", "Maximum Gaussian area (0 disables the explicit limit)", {"max-gaussian-area"}, mode.settings.max_gaussian_area);
            ::args::ValueFlag<std::string> filter(parser, "filter", "cleanup (default) or none", {"filter"});
            ::args::Flag automatic(parser, "auto", "Scale-relative automatic resolution", {"auto"});
            const CollisionMeshSettings mesh;
            ::args::Flag low_poly(parser, "low-poly", "Write a simplified triangle mesh (.obj only)", {"low-poly"});
            ::args::ValueFlag<float> tolerance(parser, "cells", "Low-poly: allowed average deviation in cells", {"tolerance"}, mesh.tolerance);
            ::args::ValueFlag<float> min_piece(parser, "size", "Low-poly: drop separate pieces shorter than this (0 keeps all)", {"min-piece"}, mesh.min_piece);
            ::args::ValueFlag<uint64_t> target_triangles(parser, "count", "Low-poly: exceed the tolerance to approach this count (0 is off)", {"target-triangles"}, mesh.target_triangles);
            ::args::Flag allow_thin_loss(parser, "allow-thin-loss", "Low-poly: fewer triangles, but thin walls and gaps may close or vanish", {"allow-thin-loss"});
            ::args::Flag overwrite(parser, "overwrite", "Replace output file(s)", {'y', "overwrite"});
            LogLevelFlag log_level(parser);
            try {
                parser.ParseArgs(std::vector<std::string>(argv + 2, argv + argc));
                if (!input || (!output && !out) || (output && out))
                    return std::unexpected("Provide input and one output path, positionally or with --output");
                if (automatic && size)
                    return std::unexpected("--auto and --voxel-size are mutually exclusive");
                mode.input_path = absolute_input_path(::args::get(input));
                mode.output_path = absolute_input_path(out ? ::args::get(out) : ::args::get(output));
                if (!native_fs::exists(mode.input_path))
                    return std::unexpected("Input not found: " + path_to_utf8(mode.input_path));
                const bool schematic = lfs::core::has_extension(mode.output_path, ".schem");
                if ((white || largest || crop) && !schematic)
                    return std::unexpected("Surface options require .schem output");
                if (low_poly) {
                    if (!lfs::core::has_extension(mode.output_path, ".obj"))
                        return std::unexpected("--low-poly requires .obj output");
                    mode.low_poly = CollisionMeshSettings{.tolerance = ::args::get(tolerance), .keep_cells = !allow_thin_loss, .min_piece = ::args::get(min_piece), .target_triangles = ::args::get(target_triangles)};
                    mode.low_poly->validate();
                } else if (tolerance || min_piece || target_triangles || allow_thin_loss) {
                    return std::unexpected("--tolerance, --min-piece, --target-triangles and --allow-thin-loss require --low-poly");
                }
                mode.surface.reject_white = white;
                mode.surface.largest_component = largest;
                auto parse_box = [](const std::string& value, glm::vec3& low, glm::vec3& high) {
                    const char* p = value.data();
                    const auto end = p + value.size();
                    for (int a = 0; a < 6; ++a) {
                        auto& v = a < 3 ? low[a] : high[a - 3];
                        auto [next, ec] = std::from_chars(p, end, v);
                        if (ec != std::errc{} || !std::isfinite(v) || (a == 5 ? next != end : next == end || *next != ','))
                            return false;
                        if (a < 5)
                            p = next + 1;
                    }
                    return glm::all(glm::lessThan(low, high));
                };
                if (crop && !parse_box(::args::get(crop), mode.surface.low, mode.surface.high))
                    return std::unexpected("Bounds require six comma-separated coordinates with minimum below maximum");
                if (!schematic && !lfs::core::has_extension(mode.output_path, ".obj") && !path_to_utf8(mode.output_path.filename()).ends_with(".voxel.json"))
                    return std::unexpected("Output must end in .voxel.json, .obj or .schem");
                if (filter && ::args::get(filter) != "cleanup" && ::args::get(filter) != "none")
                    return std::unexpected("--filter supports cleanup or none");
                mode.settings.cleanup = !filter || ::args::get(filter) == "cleanup";
                mode.settings.auto_resolution = automatic;
                mode.settings.voxel_size = schematic && !size ? .25f : ::args::get(size);
                mode.settings.opacity = ::args::get(opacity);
                mode.settings.max_gaussian_area = ::args::get(area);
                mode.settings.validate();
                std::string error;
                if (!log_level.apply(error))
                    return std::unexpected(error);
                mode.overwrite = overwrite;
                return mode;
            } catch (const ::args::Help&) {
                std::print("{}", parser.Help());
                return HelpMode{};
            } catch (const std::exception& e) {
                return std::unexpected(std::format("{}\n{}", e.what(), parser.Help()));
            }
        } else if (arg1 == "convert") {
            return parseConvertArgs(argc, argv);
        } else if (arg1 == "batch-train" || arg1 == "batch" || arg1 == "batch_train") {
            std::string err;
            if (auto parsed = parseBatchTrainArgs(argc, argv, err)) {
                return std::move(*parsed);
            }
            return std::unexpected(std::move(err));
        } else if (arg1 == "eval") {
            std::string error;
            if (auto parsed = parseEvalArgs(argc, argv, error)) {
                return std::move(*parsed);
            }
            return std::unexpected(std::move(error));
        } else if (arg1 == "mesh2splat" || arg1 == "mesh-to-splat") {
            return parseMesh2SplatArgs(argc, argv);
        } else if (arg1 == "mask-video") {
            return parseVideoMaskArgs(argc, argv);
        } else if (arg1 == "preprocess") {
            return parsePreprocessArgs(argc, argv);
        } else if (arg1 == "compare") {
            auto parsed = parseCompareArgs(argc, argv);
            if (!parsed)
                return std::unexpected(std::string(parsed.error().user_message()));
            return std::move(*parsed);
        } else if (arg1 == "licht") {
            std::string error;
            if (auto parsed = parseLichtArgs(argc, argv, error)) {
                return std::move(*parsed);
            }
            return std::unexpected(std::move(error));
        } else if (arg1 == "portal") {
            constexpr auto usage = "Usage: LichtFeld-Studio portal <sync-run|resolve-training> [options]";
            const std::string_view command = argc > 2 ? argv[2] : "";
            if (command == "--help" || command == "-h") {
                std::println("{}\n  sync-run <path>   Upload a local run file or folder"
                             "\n  resolve-training  Find or create a training and print its UUID", usage);
                return HelpMode{};
            }
            if (command != "sync-run" && command != "resolve-training")
                return std::unexpected(usage);

            ::args::ArgumentParser parser("Portal Training Board");
            parser.Prog(std::format("{} portal {}", argv[0], command));
            ::args::HelpFlag help(parser, "help", "Display help", {'h', "help"});
            ::args::Group upload, resolve;
            PortalFlag target(upload, "id-or-name", "Target training", {'t', "training"});
            ::args::Positional<std::string, PortalValueReader> path(upload, "path", "Local run file or folder");
            PortalFlag name(upload, "name", "Run name", {"run-name"});
            ::args::MapFlag<std::string, std::string> format(
                upload, "format", "auto, wal, csv, folder, folder_zip, licht or tfevents", {"format"},
                {{"auto", "auto"}, {"wal", "wal"}, {"csv", "csv"}, {"folder", "folder_zip"},
                 {"folder_zip", "folder_zip"}, {"licht", "licht"}, {"tfevents", "tfevents"}}, "auto");
            PortalFlag training(resolve, "id-or-name", "Training to find or create", {'t', "training", "title"});
            PortalFlag project(resolve, "uuid", "Origin project UUID", {"origin-project-uuid"});
            PortalFlag fingerprint(resolve, "fingerprint", "Dataset fingerprint", {"dataset-fingerprint"});
            const bool sync = command == "sync-run";
            parser.Add(sync ? upload : resolve);
            try {
                parser.ParseArgs(std::vector<std::string>(argv + 3, argv + argc));
                if (sync && !path)
                    return std::unexpected("portal sync-run requires a local run path");
                PortalMode mode;
                mode.action = sync ? PortalMode::Action::SYNC_RUN : PortalMode::Action::RESOLVE_TRAINING;
                mode.path = utf8_to_path(*path);
                mode.training = sync ? *target : *training;
                mode.run_name = *name;
                mode.format = *format;
                mode.origin_project_uuid = *project;
                mode.dataset_fingerprint = *fingerprint;
                return mode;
            } catch (const ::args::Help&) {
                std::print("{}", parser.Help());
                return HelpMode{};
            } catch (const ::args::Error& e) {
                return std::unexpected(e.what());
            }
        } else if (arg1 == "plugin") {
            if (argc < 3) {
                return std::unexpected("Usage: LichtFeld-Studio plugin <create|check|list> [name]");
            }

            const std::string_view subcmd = argv[2];
            PluginMode mode;

            if (subcmd == "create") {
                if (argc < 4) {
                    return std::unexpected("Usage: LichtFeld-Studio plugin create <name>");
                }
                mode.command = PluginMode::Command::CREATE;
                mode.name = argv[3];
            } else if (subcmd == "check") {
                if (argc < 4) {
                    return std::unexpected("Usage: LichtFeld-Studio plugin check <name>");
                }
                mode.command = PluginMode::Command::CHECK;
                mode.name = argv[3];
            } else if (subcmd == "list") {
                mode.command = PluginMode::Command::LIST;
            } else if (subcmd == "-h" || subcmd == "--help") {
                std::print(R"(Usage: LichtFeld-Studio plugin <command> [name]

Commands:
  create <name>   Create plugin with venv and VS Code config
  check <name>    Validate plugin structure
  list            List installed plugins
)");
                return HelpMode{};
            } else {
                return std::unexpected(std::format("Unknown plugin command: {}", subcmd));
            }

            return mode;
        } else {
            auto result = parse_args_and_params(argc, argv);
            if (!result)
                return std::unexpected(result.error());
            return TrainingMode{std::move(*result)};
        }
    } else {
        auto result = parse_args_and_params(argc, argv);
        if (!result)
            return std::unexpected(result.error());
        return TrainingMode{std::move(*result)};
    }
}
