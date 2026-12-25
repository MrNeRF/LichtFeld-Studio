/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/parameters.hpp"
#include "core/file_extensions.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/optimization_properties.hpp"
#include "core/optimization_step_schedule.hpp"
#include "core/path_utils.hpp"
#include "core/project_path.hpp"
#include "core/property_registry.hpp"
#include <algorithm>
#include <any>
#include <array>
#include <cassert>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <ctime>

#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <ranges>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace lfs::core {
    namespace param {
        namespace {
            using prop::PropertyMeta;
            using prop::PropertyObjectRef;
            using prop::PropertyRegistry;
            using prop::PropType;

            [[nodiscard]] float mrnf_shs_lr_for_capacity(const int max_cap) {
                constexpr double kReferenceCapacity = 1'000'000.0;
                const double cap = std::max(static_cast<double>(max_cap), kReferenceCapacity);
                return static_cast<float>(0.005 * std::sqrt(kReferenceCapacity / cap));
            }

            [[nodiscard]] float mrnf_grow_fraction_for_capacity(const int max_cap) {
                constexpr double kReferenceCapacity = 1'000'000.0;
                constexpr double kSaturationCapacity = 5'000'000.0;
                constexpr double kAtReference = 0.0758;
                constexpr double kAtSaturation = 0.12;
                const double cap = std::clamp(static_cast<double>(max_cap),
                                              kReferenceCapacity, kSaturationCapacity);
                const double t = std::log(cap / kReferenceCapacity) /
                                 std::log(kSaturationCapacity / kReferenceCapacity);
                return static_cast<float>(kAtReference + t * (kAtSaturation - kAtReference));
            }

            [[nodiscard]] std::string_view optimization_json_key(const PropertyMeta& meta) {
                return meta.json_key.empty() ? std::string_view(meta.id) : std::string_view(meta.json_key);
            }

            [[nodiscard]] prop::PropertyGroup optimization_property_snapshot() {
                ensure_optimization_properties_registered();
                auto group = PropertyRegistry::instance().get_group_snapshot("optimization");
                if (!group)
                    throw std::runtime_error("Optimization property registry is unavailable");
                return std::move(*group);
            }

            [[nodiscard]] std::optional<std::string> validate_registered_optimization_enums(
                const nlohmann::json& json) {
                if (!json.is_object())
                    return std::nullopt;

                const auto group = optimization_property_snapshot();
                for (const auto& meta : group.properties) {
                    if (meta.type != PropType::Enum)
                        continue;

                    const std::string key(optimization_json_key(meta));
                    if (!json.contains(key))
                        continue;

                    std::string accepted_values;
                    for (const auto& item : meta.enum_items) {
                        if (!accepted_values.empty())
                            accepted_values += ", ";
                        accepted_values += item.wire_value.empty() ? item.identifier : item.wire_value;
                    }

                    const auto& value = json.at(key);
                    if (!value.is_string()) {
                        return std::format(
                            "Invalid value {} for optimization field '{}'; accepted values: {}",
                            value.dump(), meta.id, accepted_values);
                    }

                    const auto wire_value = value.get<std::string>();
                    const auto item = std::ranges::find_if(meta.enum_items, [&wire_value](const auto& candidate) {
                        const auto& candidate_wire = candidate.wire_value.empty()
                                                         ? candidate.identifier
                                                         : candidate.wire_value;
                        return candidate_wire == wire_value;
                    });
                    if (item == meta.enum_items.end()) {
                        return std::format(
                            "Invalid value '{}' for optimization field '{}'; accepted values: {}",
                            wire_value, meta.id, accepted_values);
                    }
                }
                return std::nullopt;
            }

            [[nodiscard]] bool is_json_integer(const nlohmann::json& value) {
                return value.is_number_integer() || value.is_number_unsigned();
            }

            [[nodiscard]] bool is_json_int32(const nlohmann::json& value) {
                return is_json_integer(value) &&
                       value.get<long double>() >= std::numeric_limits<int>::min() &&
                       value.get<long double>() <= std::numeric_limits<int>::max();
            }

            [[nodiscard]] bool is_json_size_t(const nlohmann::json& value) {
                return is_json_integer(value) && value.get<long double>() >= 0.0L &&
                       value.get<long double>() <= std::numeric_limits<size_t>::max();
            }

            [[nodiscard]] std::string_view optimization_json_type_name(const PropType type) {
                switch (type) {
                case PropType::Bool: return "boolean";
                case PropType::Int: return "integer";
                case PropType::Float: return "number";
                case PropType::String:
                case PropType::Enum: return "string";
                case PropType::SizeT: return "non-negative integer";
                case PropType::Vec3:
                case PropType::Color3: return "array of 3 numbers";
                case PropType::IntVector: return "array of integers";
                case PropType::FloatVector: return "array of numbers";
                default: return "valid JSON value";
                }
            }

            [[nodiscard]] bool optimization_json_type_matches(
                const PropType type,
                const nlohmann::json& value) {
                switch (type) {
                case PropType::Bool: return value.is_boolean();
                case PropType::Int: return is_json_int32(value);
                case PropType::Float: return value.is_number();
                case PropType::String:
                case PropType::Enum: return value.is_string();
                case PropType::SizeT: return is_json_size_t(value);
                case PropType::Vec3:
                case PropType::Color3:
                    return value.is_array() && value.size() == 3 &&
                           std::ranges::all_of(value, [](const auto& component) { return component.is_number(); });
                case PropType::IntVector:
                    return value.is_array() && std::ranges::all_of(value, is_json_integer);
                case PropType::FloatVector:
                    return value.is_array() && std::ranges::all_of(value, [](const auto& item) { return item.is_number(); });
                default: return true;
                }
            }

            [[nodiscard]] std::optional<std::string> validate_optimization_json_types(
                const nlohmann::json& json) {
                if (!json.is_object())
                    return std::nullopt;
                const auto check = [&json](const std::string_view key, const std::string_view expected, auto predicate)
                    -> std::optional<std::string> {
                    if (json.contains(key) && !predicate(json.at(key)))
                        return std::format("Invalid type for optimization.{}; expected {}", key, expected);
                    return std::nullopt;
                };
                if (auto error = check("strategy", "string", [](const auto& value) { return value.is_string(); }))
                    return error;
                if (auto error = check("enable_save_eval_images", "boolean", [](const auto& value) { return value.is_boolean(); }))
                    return error;
                if (auto error = check("ppisp_sidecar_path", "string", [](const auto& value) { return value.is_string(); }))
                    return error;
                if (auto error = check("bg_image_path", "string", [](const auto& value) { return value.is_string(); }))
                    return error;

                const auto group = optimization_property_snapshot();
                for (const auto& meta : group.properties) {
                    const std::string key(optimization_json_key(meta));
                    if (!json.contains(key))
                        continue;
                    const auto& value = json.at(key);
                    if (!optimization_json_type_matches(meta.type, value)) {
                        return std::format(
                            "Invalid type for optimization.{}; expected {}",
                            meta.id, optimization_json_type_name(meta.type));
                    }
                }

                for (const auto& key : {"eval_steps", "save_steps"}) {
                    if (!json.contains(key))
                        continue;
                    const auto& value = json.at(key);
                    if (!value.is_array() || !std::ranges::all_of(value, is_json_size_t)) {
                        return std::format(
                            "Invalid type for optimization.{}; expected array of non-negative integers",
                            key);
                    }
                }
                if (json.contains("bg_color")) {
                    const auto& value = json.at("bg_color");
                    if (!value.is_array() || value.size() != 3 ||
                        !std::ranges::all_of(value, [](const auto& component) { return component.is_number(); })) {
                        return "Invalid type for optimization.bg_color; expected array of 3 numbers";
                    }
                }
                return std::nullopt;
            }

            [[nodiscard]] std::optional<std::string> validate_dataset_json_types(const nlohmann::json& json) {
                if (!json.is_object())
                    return std::nullopt;
                const auto check = [&json](const std::string_view key, const std::string_view expected, auto predicate)
                    -> std::optional<std::string> {
                    if (json.contains(key) && !predicate(json.at(key)))
                        return std::format("Invalid type for dataset.{}; expected {}", key, expected);
                    return std::nullopt;
                };
                if (auto error = check("data_path", "string", [](const auto& v) { return v.is_string(); }))
                    return error;
                if (auto error = check("output_folder", "string", [](const auto& v) { return v.is_string(); }))
                    return error;
                if (auto error = check("output_path", "string", [](const auto& v) { return v.is_string(); }))
                    return error;
                if (auto error = check("images", "string", [](const auto& v) { return v.is_string(); }))
                    return error;
                if (auto error = check("resize_factor", "integer", is_json_int32))
                    return error;
                if (auto error = check("max_width", "integer", is_json_int32))
                    return error;
                if (auto error = check("min_track_length", "integer", is_json_int32))
                    return error;
                if (auto error = check("dataloader_seed", "integer", is_json_int32))
                    return error;
                if (auto error = check("test_every", "integer", is_json_int32))
                    return error;
                if (auto error = check("timelapse_images", "array of strings", [](const auto& v) { return v.is_array() && std::ranges::all_of(v, [](const auto& item) { return item.is_string(); }); }))
                    return error;
                if (auto error = check("timelapse_every", "integer", is_json_int32))
                    return error;
                if (auto error = check("output_name", "string", [](const auto& v) { return v.is_string(); }))
                    return error;
                if (auto error = check("invert_masks", "boolean", [](const auto& v) { return v.is_boolean(); }))
                    return error;
                if (auto error = check("mask_threshold", "number", [](const auto& v) { return v.is_number(); }))
                    return error;
                if (auto error = check("centralize_dataset", "string", [](const auto& v) { return v.is_string(); }))
                    return error;
                if (auto error = check("camera_masks", "array of camera mask specs", [](const nlohmann::json& v) {
                        return v.is_array() && std::ranges::all_of(v, [](const nlohmann::json& item) {
                                   if (item.is_string())
                                       return parse_camera_mask_spec(item.get<std::string>()).has_value();
                                   return item.is_object() &&
                                          item.contains("file") && item["file"].is_string() &&
                                          (!item.contains("camera") || item["camera"].is_string());
                               });
                    }))
                    return error;
                if (auto error = check("loading_params", "object", [](const auto& v) { return v.is_object(); }))
                    return error;
                if (json.contains("loading_params")) {
                    const auto& loading = json.at("loading_params");
                    for (const auto key : {"use_cpu_memory", "print_cache_status", "use_16bit_color", "use_8bit_color"}) {
                        if (loading.contains(key) && !loading.at(key).is_boolean())
                            return std::format("Invalid type for dataset.loading_params.{}; expected boolean", key);
                    }
                    for (const auto key : {"min_cpu_free_memory_ratio", "min_cpu_free_GB", "sharpen_amount",
                                           "sharpen_radius", "sharpen_threshold"}) {
                        if (loading.contains(key) && !loading.at(key).is_number())
                            return std::format("Invalid type for dataset.loading_params.{}; expected number", key);
                    }
                    if (loading.contains("input_lut") && !loading.at("input_lut").is_string())
                        return "Invalid type for dataset.loading_params.input_lut; expected string";
                    if (loading.contains("sharpen_kernel")) {
                        const auto& kernel = loading.at("sharpen_kernel");
                        if (!kernel.is_string() || !sharpen_kernel_from_string(kernel.get<std::string>()))
                            return std::format("Invalid value {} for dataset.loading_params.sharpen_kernel; expected "
                                               "usm, laplacian4 or laplacian8",
                                               kernel.dump());
                    }
                    if (loading.contains("print_status_freq_num") && !is_json_int32(loading.at("print_status_freq_num")))
                        return "Invalid type for dataset.loading_params.print_status_freq_num; expected integer";
                }
                return std::nullopt;
            }

            [[nodiscard]] std::optional<std::string> validate_server_json_types(const nlohmann::json& json) {
                if (!json.is_object())
                    return std::nullopt;
                if (json.contains("tcp_server_connection_port") &&
                    !is_json_int32(json.at("tcp_server_connection_port")))
                    return "Invalid type for server.tcp_server_connection_port; expected integer";
                if (json.contains("tcp_broadcast_connection_port") &&
                    !is_json_int32(json.at("tcp_broadcast_connection_port")))
                    return "Invalid type for server.tcp_broadcast_connection_port; expected integer";
                if (json.contains("tcp_connection") && !json.at("tcp_connection").is_boolean())
                    return "Invalid type for server.tcp_connection; expected boolean";
                return std::nullopt;
            }

            void write_registered_optimization_properties(
                nlohmann::json& json,
                const OptimizationParameters& params) {
                const auto group = optimization_property_snapshot();
                const auto ref = PropertyObjectRef::cpp(
                    const_cast<OptimizationParameters*>(&params));

                for (const auto& meta : group.properties) {
                    if (!meta.getter)
                        throw std::runtime_error("Optimization property has no getter: " + meta.id);

                    const std::string key(optimization_json_key(meta));
                    const auto value = meta.getter(ref);
                    switch (meta.type) {
                    case PropType::Bool:
                        json[key] = std::any_cast<bool>(value);
                        break;
                    case PropType::Int:
                        json[key] = std::any_cast<int>(value);
                        break;
                    case PropType::Float:
                        json[key] = std::any_cast<float>(value);
                        break;
                    case PropType::String:
                        json[key] = std::any_cast<std::string>(value);
                        break;
                    case PropType::SizeT:
                        json[key] = std::any_cast<size_t>(value);
                        break;
                    case PropType::Enum: {
                        const int enum_value = std::any_cast<int>(value);
                        const auto item = std::ranges::find_if(meta.enum_items, [enum_value](const auto& candidate) {
                            return candidate.value == enum_value;
                        });
                        if (item == meta.enum_items.end())
                            throw std::runtime_error("Optimization enum has an invalid value: " + meta.id);
                        json[key] = item->wire_value.empty() ? item->identifier : item->wire_value;
                        break;
                    }
                    default:
                        throw std::runtime_error("Unsupported registered optimization JSON type: " + meta.id);
                    }
                }
            }

            void read_registered_optimization_properties(
                const nlohmann::json& json,
                OptimizationParameters& params,
                const bool skip_missing = false) {
                const auto group = optimization_property_snapshot();
                auto ref = PropertyObjectRef::cpp(&params);

                for (const auto& meta : group.properties) {
                    const std::string key(optimization_json_key(meta));
                    if (!json.contains(key) && (skip_missing || !meta.json_required))
                        continue;

                    const auto& value = json.at(key);
                    if (meta.id == "strategy")
                        continue;
                    if (!meta.setter)
                        throw std::runtime_error("Optimization property has no setter: " + meta.id);

                    switch (meta.type) {
                    case PropType::Bool:
                        meta.setter(ref, std::any(value.get<bool>()));
                        break;
                    case PropType::Int:
                        meta.setter(ref, std::any(value.get<int>()));
                        break;
                    case PropType::Float:
                        meta.setter(ref, std::any(value.get<float>()));
                        break;
                    case PropType::String:
                        meta.setter(ref, std::any(value.get<std::string>()));
                        break;
                    case PropType::SizeT:
                        meta.setter(ref, std::any(value.get<size_t>()));
                        break;
                    case PropType::Enum: {
                        auto wire_value = value.get<std::string>();
                        if (meta.id == "bg_mode" && wire_value == "skybox")
                            wire_value = "skysphere";
                        const auto item = std::ranges::find_if(meta.enum_items, [&wire_value](const auto& candidate) {
                            const auto& candidate_wire = candidate.wire_value.empty()
                                                             ? candidate.identifier
                                                             : candidate.wire_value;
                            return candidate_wire == wire_value;
                        });
                        if (item == meta.enum_items.end()) {
                            LOG_WARN("Unknown enum value '{}' for optimization field '{}'; keeping current value",
                                     wire_value, meta.id);
                            break;
                        }
                        meta.setter(ref, std::any(item->value));
                        break;
                    }
                    default:
                        throw std::runtime_error("Unsupported registered optimization JSON type: " + meta.id);
                    }
                }
            }

            nlohmann::json parse_overlay_object(const std::string_view text) {
                if (text.empty())
                    return nlohmann::json::object();
                auto parsed = nlohmann::json::parse(text);
                if (!parsed.is_object())
                    return nlohmann::json::object();
                return parsed;
            }

            bool overlay_has_key(const std::string_view text, const std::string_view key) {
                if (text.empty() || key.empty())
                    return false;
                return parse_overlay_object(text).contains(key);
            }

            // Whether the values hold a step count, a step list or the step factor.
            bool sets_step_values(const nlohmann::json& json) {
                const auto given = [&json](const auto& field) { return json.contains(field.name); };
                return json.contains("steps_scaler") ||
                       std::ranges::any_of(step_counts, given) || std::ranges::any_of(step_lists, given);
            }

            // Older builds keep both keys as unknown data while rewriting steps_scaler,
            // so the image share is trusted only next to the total it was written with.
            std::optional<float> stored_image_count_scaler(const nlohmann::json& json, const float steps_scaler) {
                if (!json.contains("image_count_scaler") || !json.contains("image_count_scaler_total"))
                    return std::nullopt;
                if (json.at("image_count_scaler_total").get<float>() != steps_scaler)
                    return std::nullopt;
                return json.at("image_count_scaler").get<float>();
            }

            void apply_optimization_json_overlay(
                OptimizationParameters& params,
                const nlohmann::json& json,
                const bool skip_missing = false) {
                std::optional<RasterBackendId> backend;
                if (json.contains("raster_backend")) {
                    const auto name = json.at("raster_backend").get<std::string>();
                    backend = parse_training_backend(name);
                    if (!backend)
                        throw std::invalid_argument("Unknown training raster_backend: " + name);
                    if (json.contains("gut")) {
                        const bool gut = json.at("gut").get<bool>();
                        const auto boolean_backend = gut
                                                         ? RasterBackendId::ThreeDGUT
                                                         : RasterBackendId::ThreeDGS;
                        if (*backend != boolean_backend) {
                            throw std::invalid_argument(std::format(
                                "Conflicting raster_backend '{}' and gut={}; set both consistently or specify only one",
                                name, gut));
                        }
                    }
                }
                if (json.contains("strategy")) {
                    const auto strategy = json.at("strategy").get<std::string>();
                    if (const auto canonical = canonical_strategy_name(strategy); !canonical.empty()) {
                        params.strategy = std::string(canonical);
                    } else {
                        LOG_WARN("Invalid strategy '{}' in JSON, using default", strategy);
                    }
                }
                if (skip_missing && json.contains("training_profile") && json.at("training_profile").is_string()) {
                    const auto profile = json.at("training_profile").get<std::string>();
                    if (const auto canonical = canonical_training_profile_name(profile); !canonical.empty()) {
                        params.apply_training_profile(canonical);
                    } else {
                        LOG_WARN("Invalid training_profile '{}' in override JSON, ignoring", profile);
                    }
                }
                if (skip_missing && json.contains("training_schedule") && json.at("training_schedule").is_string()) {
                    // Sets the steps too, before the values below replace them. A file that lists steps next to "fast"
                    // means those steps.
                    const auto canonical =
                        canonical_training_schedule_name(json.at("training_schedule").get<std::string>());
                    if (canonical == kTrainingScheduleLinear ||
                        (canonical == kTrainingScheduleFast && !params.fast_schedule && !sets_step_values(json)))
                        params.apply_training_schedule(canonical);
                }
                if (const auto removed = json.find("background_improvements");
                    removed != json.end() && removed->is_boolean() && removed->get<bool>()) {
                    LOG_WARN("Ignoring background_improvements: the option was removed and MRNF trains with its default profile");
                }
                if (const auto removed = json.find("hard_clip_stop_iter");
                    removed != json.end() && removed->is_number_integer() && removed->get<int>() != 0) {
                    LOG_WARN("Ignoring hard_clip_stop_iter: MRNF no longer hard-clips splats by screen share");
                }
                constexpr float kRemovedOversizeSplitDefault = 0.15f;
                if (const auto removed = json.find("oversize_split_fraction");
                    removed != json.end() && removed->is_number() && removed->get<float>() > 0.0f &&
                    removed->get<float>() != kRemovedOversizeSplitDefault) {
                    LOG_WARN("Ignoring oversize_split_fraction: MRNF no longer reserves growth for oversized splats");
                }
                read_registered_optimization_properties(json, params, skip_missing);
                if (json.contains("training_schedule")) {
                    if (const auto canonical = canonical_training_schedule_name(params.training_schedule);
                        !canonical.empty()) {
                        params.training_schedule = std::string(canonical);
                    } else {
                        LOG_WARN("Invalid training_schedule '{}' in JSON", params.training_schedule);
                    }
                }
                if (json.contains("bg_mode")) {
                    params.bg_modulation = (params.bg_mode == BackgroundMode::Modulation);
                }
                if (const auto image_count_scaler = stored_image_count_scaler(json, params.steps_scaler))
                    params.image_count_scaler = *image_count_scaler;
                if (const auto marker = json.find("fast_schedule"); marker != json.end())
                    params.fast_schedule = marker->get<bool>() && is_mrnf_strategy(params.strategy);

                if (backend)
                    params.set_raster_backend(*backend);

                if (json.contains("eval_steps")) {
                    params.eval_steps.clear();
                    for (const auto& step : json.at("eval_steps"))
                        params.eval_steps.push_back(step.get<size_t>());
                }
                if (json.contains("save_steps")) {
                    params.save_steps.clear();
                    for (const auto& step : json.at("save_steps"))
                        params.save_steps.push_back(step.get<size_t>());
                }
                if (json.contains("enable_save_eval_images"))
                    params.enable_save_eval_images = json.at("enable_save_eval_images");
                if (json.contains("ppisp_sidecar_path")) {
                    params.ppisp_sidecar_path =
                        utf8_to_path(json.at("ppisp_sidecar_path").get<std::string>());
                }
                if (json.contains("bg_color") && json.at("bg_color").is_array() &&
                    json.at("bg_color").size() == 3) {
                    params.bg_color = {
                        json.at("bg_color")[0],
                        json.at("bg_color")[1],
                        json.at("bg_color")[2]};
                }
                if (json.contains("bg_image_path")) {
                    params.bg_image_path =
                        utf8_to_path(json.at("bg_image_path").get<std::string>());
                }

                if (json.contains("depth_loss_mode") &&
                    (params.depth_loss_mode == "pearson" ||
                     params.depth_loss_mode == "adaptive-warped-l1")) {
                    LOG_WARN(
                        "Migrating legacy depth loss mode '{}' to 'ssi'; the current depth "
                        "pipeline auto-detects whether the prior stores depth or disparity",
                        params.depth_loss_mode);
                    params.depth_loss_mode = "ssi";
                }
                if (params.depth_loss_mode == "ssi-depth" &&
                    json.contains("depth_loss_mode_v2") && json.at("depth_loss_mode_v2").is_string()) {
                    const auto v2 = json.at("depth_loss_mode_v2").get<std::string>();
                    if (!v2.empty()) {
                        params.depth_loss_mode = v2;
                    }
                }
            }

            void apply_dataset_json_overlay(DatasetConfig& dataset, const nlohmann::json& j) {
                if (j.contains("data_path"))
                    dataset.data_path = utf8_to_path(j["data_path"].get<std::string>());
                if (j.contains("output_folder"))
                    dataset.output_path = utf8_to_path(j["output_folder"].get<std::string>());
                if (j.contains("output_path"))
                    dataset.output_path = utf8_to_path(j["output_path"].get<std::string>());
                if (j.contains("images"))
                    dataset.images = j["images"].get<std::string>();
                if (j.contains("resize_factor"))
                    dataset.resize_factor = j["resize_factor"].get<int>();
                if (j.contains("max_width"))
                    dataset.max_width = j["max_width"].get<int>();
                if (j.contains("min_track_length"))
                    dataset.min_track_length = j["min_track_length"].get<int>();
                if (j.contains("dataloader_seed"))
                    dataset.dataloader_seed = j["dataloader_seed"].get<int>();
                if (j.contains("test_every"))
                    dataset.test_every = j["test_every"].get<int>();
                if (j.contains("timelapse_images"))
                    dataset.timelapse_images = j["timelapse_images"].get<std::vector<std::string>>();
                if (j.contains("timelapse_every"))
                    dataset.timelapse_every = j["timelapse_every"].get<int>();
                if (j.contains("output_name"))
                    dataset.output_name = j["output_name"].get<std::string>();
                if (j.contains("invert_masks"))
                    dataset.invert_masks = j["invert_masks"].get<bool>();
                if (j.contains("mask_threshold"))
                    dataset.mask_threshold = j["mask_threshold"].get<float>();
                if (j.contains("centralize_dataset"))
                    dataset.centralize_dataset = j["centralize_dataset"].get<std::string>();
                if (j.contains("camera_masks") && j["camera_masks"].is_array()) {
                    dataset.camera_masks.clear();
                    for (const auto& entry : j["camera_masks"]) {
                        if (entry.is_object() && entry.contains("file") && entry["file"].is_string()) {
                            dataset.camera_masks.push_back(CameraMaskSpec{
                                .camera = entry.value("camera", std::string{}),
                                .file = utf8_to_path(entry["file"].get<std::string>()),
                            });
                        } else if (entry.is_string()) {
                            if (auto parsed = parse_camera_mask_spec(entry.get<std::string>()))
                                dataset.camera_masks.push_back(std::move(*parsed));
                        }
                    }
                }
                if (j.contains("loading_params") && j["loading_params"].is_object()) {
                    const auto& loading = j["loading_params"];
                    auto merged = dataset.loading_params.to_json();
                    for (auto it = loading.begin(); it != loading.end(); ++it)
                        merged[it.key()] = it.value();
                    dataset.loading_params = LoadingParams::from_json(merged);
                }
            }

            [[nodiscard]] lfs::Error config_import_error(std::string detail, const std::filesystem::path& path) {
                lfs::SmallFields fields;
                fields.add("path", path_to_utf8(path));
                return lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::InvalidArgument,
                    .domain = lfs::ErrorDomain::IO,
                    .user_message = "The config file could not be imported.",
                    .detail = std::move(detail),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                    .fields = std::move(fields),
                });
            }

            std::expected<nlohmann::json, std::string> read_json_file(const std::filesystem::path& path) {
                if (!lfs::core::native_fs::exists(path)) {
                    return std::unexpected(std::format("Config file not found: {}", path_to_utf8(path)));
                }

                std::ifstream file;
                if (!open_file_for_read(path, file)) {
                    return std::unexpected(std::format("Cannot open config: {}", path_to_utf8(path)));
                }

                try {
                    std::stringstream buffer;
                    buffer << file.rdbuf();
                    return nlohmann::json::parse(buffer.str());
                } catch (const nlohmann::json::parse_error& e) {
                    return std::unexpected(std::format("JSON parse error in {}: {}", path_to_utf8(path), e.what()));
                }
            }
        } // namespace

        lfs::Result<nlohmann::json> read_config_json(const std::filesystem::path& path) {
            auto result = read_json_file(path);
            if (!result)
                return config_import_error(std::move(result.error()), path);
            return std::move(*result);
        }

        namespace {
            constexpr size_t kScheduleBaseViews = 300;

            template <typename Scale>
            void scale_schedule(OptimizationParameters& p, Scale scale) {
                for (const auto& field : step_counts) {
                    auto& count = p.*field.member;
                    count = std::max(field.minimum, scale(count));
                }
                for (const auto& field : step_lists) {
                    auto* steps = &(p.*field.member);
                    std::set<size_t> unique;
                    for (const size_t step : *steps) {
                        if (const size_t scaled = scale(step); scaled > 0)
                            unique.insert(scaled);
                    }
                    steps->assign(unique.begin(), unique.end());
                }
            }
        } // namespace

        nlohmann::json capture_step_schedule(const OptimizationParameters& p) {
            nlohmann::json fields = {{"steps_scaler", p.steps_scaler}, {"image_count_scaler", p.image_count_scaler}};
            for (const auto& field : core::param::step_counts)
                fields[field.name] = p.*field.member;
            for (const auto& field : core::param::step_lists)
                fields[field.name] = p.*field.member;
            // The automatic schedule also sets two warm-ups that step scaling leaves alone.
            if (p.fast_schedule) {
                fields["fast_schedule"] = true;
                fields["exposure_correction_grid_start_iter"] = p.exposure_correction_grid_start_iter;
                fields["ppisp_warmup_steps"] = p.ppisp_warmup_steps;
            }
            return fields;
        }

        void restore_step_schedule(OptimizationParameters& p, const nlohmann::json& fields) {
            fields.at("steps_scaler").get_to(p.steps_scaler);
            fields.at("image_count_scaler").get_to(p.image_count_scaler);
            for (const auto& field : core::param::step_counts)
                fields.at(field.name).get_to(p.*field.member);
            for (const auto& field : core::param::step_lists)
                fields.at(field.name).get_to(p.*field.member);
            const bool automatic = fields.value("fast_schedule", false);
            if (automatic) {
                fields.at("exposure_correction_grid_start_iter").get_to(p.exposure_correction_grid_start_iter);
                fields.at("ppisp_warmup_steps").get_to(p.ppisp_warmup_steps);
            } else if (p.fast_schedule) {
                const auto defaults = OptimizationParameters::defaults_for_strategy(p.strategy);
                p.exposure_correction_grid_start_iter = defaults.exposure_correction_grid_start_iter;
                p.ppisp_warmup_steps = defaults.ppisp_warmup_steps;
            }
            p.fast_schedule = automatic;
        }

        bool valid_temporal_step_source(const std::string_view strategy, const nlohmann::json& fields) {
            if (!fields.is_object() || !is_valid_strategy_name(strategy))
                return false;
            try {
                auto source = OptimizationParameters::defaults_for_strategy(strategy);
                const auto is_step = [](const nlohmann::json& value) {
                    return value.is_number_unsigned() || (value.is_number_integer() && value.get<int64_t>() >= 0);
                };
                for (const auto& field : step_counts) {
                    if (!is_step(fields.at(field.name)))
                        return false;
                }
                for (const auto& field : step_lists) {
                    const auto& list = fields.at(field.name);
                    if (!list.is_array() || !std::ranges::all_of(list, is_step))
                        return false;
                }
                restore_step_schedule(source, fields);
                return fields.at("steps_scaler").is_number() &&
                       fields.at("image_count_scaler").is_number() &&
                       source.validate().empty();
            } catch (const nlohmann::json::exception&) {
                return false;
            }
        }

        float image_count_scaler_for_views(const size_t num_train_views) noexcept {
            return num_train_views <= kScheduleBaseViews
                       ? 1.0f
                       : static_cast<float>(num_train_views) / static_cast<float>(kScheduleBaseViews);
        }

        size_t views_for_image_count_scaler(const float image_count_scaler) noexcept {
            const double views = static_cast<double>(image_count_scaler) * static_cast<double>(kScheduleBaseViews);
            if (!std::isfinite(views) || views <= static_cast<double>(kScheduleBaseViews))
                return kScheduleBaseViews;
            return static_cast<size_t>(std::llround(std::min(views, 0x1p53)));
        }

        size_t automatic_mrnf_target_iterations(const size_t num_train_views) noexcept {
            if (num_train_views <= kScheduleBaseViews)
                return kAutomaticMrnfBaseIterations;
            constexpr double quantum = static_cast<double>(kAutomaticMrnfStepQuantum);
            const double scaler = static_cast<double>(num_train_views) / static_cast<double>(kScheduleBaseViews);
            const double raw =
                static_cast<double>(kAutomaticMrnfBaseIterations) * std::pow(scaler, kAutomaticMrnfScaleExponent);
            const double target = std::round(raw / quantum) * quantum;
            return static_cast<size_t>(std::min(target, static_cast<double>(std::numeric_limits<int>::max())));
        }

        size_t fast_schedule_refine_every(const size_t target_iterations) noexcept {
            const double interval = 125.0 * std::pow(static_cast<double>(target_iterations) / 16000.0, 0.35);
            return static_cast<size_t>(std::llround(std::clamp(interval, 100.0, 240.0)));
        }

        bool has_explicit_steps(const ExplicitTrainingOverrides& overrides) {
            return sets_step_values(parse_overlay_object(overrides.optimization_json));
        }

        void OptimizationParameters::scale_steps(const float ratio) {
            scale_schedule(*this, [ratio](const size_t step) {
                const float product = static_cast<float>(step) * ratio;
                if (!std::isfinite(product) || product >= 0x1p63f || product < -0x1p63f)
                    return std::numeric_limits<size_t>::max();
                return static_cast<size_t>(std::llround(product));
            });
        }

        OptimizationParameters OptimizationParameters::scaled_to_iterations(const size_t target) const {
            constexpr uint64_t limit = std::numeric_limits<int>::max();
            if (!iterations || iterations > limit || !target || target > limit)
                throw std::invalid_argument("Iteration count is outside the trainer range");
            const float previous_factor = steps_scaler > 0.0f ? steps_scaler : 1.0f;
            const double factor = previous_factor * (static_cast<double>(target) / iterations);
            if (!std::isfinite(factor) || factor > std::numeric_limits<float>::max())
                throw std::invalid_argument("Step scaling factor is outside the supported range");
            auto scaled = *this;
            scaled.steps_scaler = static_cast<float>(factor);
            const float legacy_ratio = scaled.steps_scaler / previous_factor;
            const uint64_t half = iterations / 2;
            // Largest input whose rounded product still fits a signed trainer step.
            const uint64_t last_reachable = ((limit + 1) * iterations - 1 - half) / target;
            const auto unreachable = [&](size_t step) { return step > last_reachable; };
            std::erase_if(scaled.eval_steps, unreachable);
            std::erase_if(scaled.save_steps, unreachable);
            scale_schedule(scaled, [&](const size_t step) {
                if (unreachable(step))
                    throw std::invalid_argument("Scaled step exceeds the trainer limit");
                if (step == iterations)
                    return target;
                const uint64_t value = (static_cast<uint64_t>(step) * target + half) / iterations;
                constexpr size_t consecutive_float_integers = size_t{1} << std::numeric_limits<float>::digits;
                if (std::max({iterations, target, step}) <= consecutive_float_integers && value <= consecutive_float_integers)
                    return static_cast<size_t>(std::llround(static_cast<float>(step) * legacy_ratio));
                return static_cast<size_t>(value);
            });
            return scaled;
        }

        float OptimizationParameters::color_variance_weight_at(const int iteration) const {
            return iteration > 0 && static_cast<size_t>(iteration) > color_variance_warmup_iters
                       ? color_variance_weight
                       : 0.0f;
        }

        void OptimizationParameters::apply_step_scaling() {
            if (steps_scaler <= 0.f || steps_scaler == 1.f)
                return;
            LOG_INFO("Scaling training steps by factor: {}", steps_scaler);
            scale_steps(steps_scaler);
        }

        bool OptimizationParameters::supports_automatic_schedule() const {
            return is_mrnf_strategy(strategy) && !gut && !use_lidar_priors && !colors_only &&
                   canonical_training_profile_name(training_profile) != kTrainingProfileLidar;
        }

        void OptimizationParameters::apply_automatic_schedule(
            const size_t num_train_views, const ExplicitTrainingOverrides* const overrides) {
            if (!is_mrnf_strategy(strategy))
                return;
            const auto given = [overrides](const std::string_view key) {
                return overrides && overrides->has_optimization_key(key);
            };
            const auto defaults = mrnf_defaults();
            for (const auto& field : step_counts) {
                if (!given(field.name))
                    this->*field.member = defaults.*field.member;
            }

            training_schedule = std::string(kTrainingScheduleFast);
            fast_schedule = true;
            image_count_scaler = steps_scaler = image_count_scaler_for_views(num_train_views);
            iterations = automatic_mrnf_target_iterations(num_train_views);
            const auto share = [this](const double fraction) {
                return static_cast<size_t>(std::llround(fraction * static_cast<double>(iterations)));
            };
            if (!given("stop_refine"))
                stop_refine = share(0.90);
            if (!given("grow_until_iter"))
                grow_until_iter = std::min(share(0.86), stop_refine);
            if (!given("refine_every"))
                refine_every = fast_schedule_refine_every(iterations);
            if (!given("morton_reorder_interval"))
                morton_reorder_interval = std::clamp<size_t>(share(1.0 / 6.0), 2'500, 10'000);
            if (!given("eval_steps")) // The first one just before the middle of the run, on a multiple of 500
                eval_steps = {share(0.45 / 500.0) * 500, iterations};
            if (!given("save_steps"))
                save_steps = {iterations};
            if (!given("exposure_correction_grid_start_iter"))
                exposure_correction_grid_start_iter = static_cast<int>(std::clamp<size_t>(share(0.033), 300, 1'000));
            if (!given("ppisp_warmup_steps"))
                ppisp_warmup_steps = static_cast<int>(std::clamp<size_t>(share(0.030), 200, 500));
        }

        void OptimizationParameters::apply_classic_mrnf_schedule_defaults(const float image_scaler) {
            fast_schedule = false;
            if (!is_mrnf_strategy(strategy))
                return;
            const auto defaults = mrnf_defaults();
            for (const auto& field : step_counts)
                this->*field.member = defaults.*field.member;
            for (const auto& field : step_lists)
                this->*field.member = defaults.*field.member;
            exposure_correction_grid_start_iter = defaults.exposure_correction_grid_start_iter;
            ppisp_warmup_steps = defaults.ppisp_warmup_steps;
            image_count_scaler = steps_scaler = image_scaler;
            if (image_scaler != 1.0f)
                scale_steps(image_scaler);
        }

        void OptimizationParameters::apply_training_schedule(const std::string_view schedule) {
            const auto canonical = canonical_training_schedule_name(schedule);
            if (canonical.empty())
                return;
            training_schedule = std::string(canonical);
            if (canonical == kTrainingScheduleLinear) {
                if (fast_schedule)
                    apply_classic_mrnf_schedule_defaults(image_count_scaler);
            } else if (supports_automatic_schedule()) {
                apply_automatic_schedule(views_for_image_count_scaler(image_count_scaler));
            }
        }

        void OptimizationParameters::freeze_all_but_colors() {
            fast_schedule = false; // Its short warm-ups would replace the ones set below
            enable_sparsity = false;
            means_lr = means_lr_end = 0.0f;
            scaling_lr = scaling_lr_end = 0.0f;
            rotation_lr = 0.0f;
            opacity_lr = 0.0f;
            start_refine = stop_refine = grow_until_iter = 0;
            reset_every = iterations + 1;
            opacity_decay = scale_decay = 0.0f;
            opacity_reg = scale_reg = 0.0f;
            max_flatness_ratio = 0.0f;
            max_elongation_ratio = 0.0f;
            const auto share = [this](const double fraction) {
                return static_cast<int>(std::lround(static_cast<double>(iterations) * fraction));
            };
            ppisp_warmup_steps = share(1.0 / 3.0);
            exposure_correction_grid_start_iter = share(2.0 / 3.0);
        }

        void OptimizationParameters::remove_step_scaling() {
            if (steps_scaler <= 0.f || steps_scaler == 1.f)
                return;
            scale_steps(1.0f / steps_scaler);
        }

        int OptimizationParameters::resolved_total_iterations() const {
            uint64_t total = std::min(uint64_t(iterations), uint64_t(std::numeric_limits<int>::max()));
            if (enable_sparsity)
                total += uint64_t(std::max(0, popspa_sparsify_steps)) + uint64_t(std::max(0, popspa_refine_steps));
            return static_cast<int>(std::min(total, uint64_t(std::numeric_limits<int>::max())));
        }

        bool OptimizationParameters::normal_supervision_active(const int iter) const {
            if (!use_normal_loss)
                return false;
            const int total = std::max(1, resolved_total_iterations());
            if (normal_start_fraction == 1.0f)
                return iter >= total;
            const float total_f = static_cast<float>(total);
            const int start_iter = static_cast<int>(normal_start_fraction * total_f);
            if (iter < start_iter)
                return false;
            // 1.0 keeps supervision on through the inclusive last iteration.
            return normal_end_fraction >= 1.0f ||
                   static_cast<float>(iter) < normal_end_fraction * total_f;
        }

        float OptimizationParameters::scale_reg_at(const int iter) const {
            if (scale_reg_decay_power < 0.0f)
                return scale_reg;
            const float p = std::max(scale_reg_decay_power, 0.0f);
            const float t = std::clamp(static_cast<float>(iter) /
                                           static_cast<float>(std::max<size_t>(iterations, 1)),
                                       0.0f, 1.0f);
            return scale_reg * (p + 1.0f) * std::pow(1.0f - t, p);
        }

        void OptimizationParameters::resolve_mrnf_capacity_defaults() {
            if (canonical_strategy_name(strategy) != kStrategyMRNF)
                return;
            if (grow_fraction < 0.0f)
                grow_fraction = mrnf_grow_fraction_for_capacity(max_cap);
            if (shs_lr < 0.0f)
                shs_lr = mrnf_shs_lr_for_capacity(max_cap);
        }

        bool is_eval_mask_box(const std::string_view spec) {
            return spec.starts_with("bbox:");
        }

        bool is_eval_mask_cropbox(const std::string_view spec) {
            return spec == "cropbox";
        }

        bool is_eval_mask_folder(const std::string_view spec) {
            return spec.starts_with("masks:");
        }

        std::string_view eval_mask_folder(const std::string_view spec) {
            assert(is_eval_mask_folder(spec));
            return spec.substr(6);
        }

        namespace {
            template <size_t N>
            std::optional<std::array<float, N>> parse_float_list(std::string_view rest) {
                std::array<float, N> values{};
                for (size_t i = 0; i < N; ++i) {
                    const auto comma = rest.find(',');
                    if ((comma == std::string_view::npos) != (i + 1 == N))
                        return std::nullopt;
                    auto token = rest.substr(0, comma);
                    while (!token.empty() && std::isspace(static_cast<unsigned char>(token.front())))
                        token.remove_prefix(1);
                    while (!token.empty() && std::isspace(static_cast<unsigned char>(token.back())))
                        token.remove_suffix(1);
                    const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), values[i]);
                    if (token.empty() || error != std::errc{} || end != token.data() + token.size() ||
                        !std::isfinite(values[i]))
                        return std::nullopt;
                    if (comma != std::string_view::npos)
                        rest.remove_prefix(comma + 1);
                }
                return values;
            }
        } // namespace

        std::optional<std::array<float, 6>> parse_eval_mask_box(const std::string_view spec) {
            if (!is_eval_mask_box(spec))
                return std::nullopt;
            const auto box = parse_float_list<6>(spec.substr(5));
            if (!box)
                return std::nullopt;
            for (size_t axis = 0; axis < 3; ++axis) {
                if (!((*box)[axis] < (*box)[axis + 3]))
                    return std::nullopt;
            }
            return box;
        }

        std::optional<std::array<float, 3>> parse_cropbox_rotation(const std::string_view spec) {
            return parse_float_list<3>(spec);
        }

        bool is_eval_mask_depth(const std::string_view spec) {
            return spec.starts_with("depth:");
        }

        bool is_eval_mask_points(const std::string_view spec) {
            return spec == "points" || spec.starts_with("points:");
        }

        std::optional<std::string_view> eval_mask_splat_file(const std::string_view spec) {
            if (!spec.starts_with("splat:") || spec.size() == 6)
                return std::nullopt;
            return spec.substr(6);
        }

        std::optional<std::string_view> eval_mask_points_file(const std::string_view spec) {
            if (!spec.starts_with("points:") || parse_float_list<2>(spec.substr(7)))
                return std::nullopt;
            return spec.substr(7);
        }

        std::optional<std::array<int, 2>> parse_eval_mask_points(const std::string_view spec) {
            if (!is_eval_mask_points(spec))
                return std::nullopt;
            if (spec == "points" || eval_mask_points_file(spec))
                return std::array<int, 2>{2, 3};
            const auto values = parse_float_list<2>(spec.substr(7));
            if (!values)
                return std::nullopt;
            const std::array<int, 2> limits{32, 64};
            std::array<int, 2> result{};
            for (size_t i = 0; i < 2; ++i) {
                const float value = (*values)[i];
                if (value != std::floor(value) || value < 0.0f || value > static_cast<float>(limits[i]))
                    return std::nullopt;
                result[i] = static_cast<int>(value);
            }
            return result;
        }

        std::optional<std::array<float, 2>> parse_eval_mask_depth(const std::string_view spec) {
            if (!is_eval_mask_depth(spec))
                return std::nullopt;
            const auto range = parse_float_list<2>(spec.substr(6));
            if (!range || !((*range)[0] >= 0.0f) || !((*range)[0] < (*range)[1]))
                return std::nullopt;
            return range;
        }

        std::optional<std::string_view> eval_mask_mesh_file(const std::string_view spec) {
            if (spec.empty() || spec == "none" || is_eval_mask_box(spec) || is_eval_mask_cropbox(spec) || is_eval_mask_folder(spec) ||
                is_eval_mask_depth(spec) || is_eval_mask_points(spec) || eval_mask_points_file(spec) ||
                eval_mask_splat_file(spec))
                return std::nullopt;
            return spec.starts_with("mesh:") ? spec.substr(5) : spec;
        }

        std::optional<std::string_view> eval_green_infill_mesh(const OptimizationParameters& params) {
            if (!params.noise_infill_mesh.empty())
                return std::string_view{params.noise_infill_mesh};
            return eval_mask_mesh_file(params.eval_mask);
        }

        std::string normalize_eval_mask(const std::string_view spec) {
            if (spec.empty())
                return {};
            if (const auto box = parse_eval_mask_box(spec))
                return std::format("bbox:{},{},{},{},{},{}", (*box)[0], (*box)[1], (*box)[2], (*box)[3], (*box)[4], (*box)[5]);
            if (const auto range = parse_eval_mask_depth(spec))
                return std::format("depth:{},{}", (*range)[0], (*range)[1]);
            const auto normalize_path = [](const std::string_view path) {
                std::error_code error;
                auto absolute = std::filesystem::absolute(utf8_to_path(std::string(path)), error);
                if (error)
                    return std::string(path);
                auto canonical = lfs::core::native_fs::weakly_canonical(absolute, error);
                return path_to_utf8((error ? absolute : canonical).lexically_normal());
            };
            if (const auto file = eval_mask_splat_file(spec))
                return "splat:" + normalize_path(*file);
            if (const auto file = eval_mask_points_file(spec))
                return "points:" + normalize_path(*file);
            if (const auto points = parse_eval_mask_points(spec))
                return std::format("points:{},{}", (*points)[0], (*points)[1]);
            if (is_eval_mask_box(spec) || is_eval_mask_depth(spec) || is_eval_mask_points(spec) ||
                is_eval_mask_cropbox(spec))
                return std::string(spec);
            if (is_eval_mask_folder(spec))
                return "masks:" + normalize_path(eval_mask_folder(spec));
            return normalize_path(spec);
        }

        lfs::Result<std::vector<EvalPixelSet>> parse_eval_pixel_sets(const std::string_view list) {
            const auto invalid = [](std::string reason) {
                return lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::InvalidArgument,
                    .domain = lfs::ErrorDomain::Core,
                    .user_message = std::move(reason),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            };
            std::vector<EvalPixelSet> sets;
            if (list.empty())
                return sets;
            std::string_view rest = list;
            while (true) {
                const auto comma = rest.find(',');
                auto entry = rest.substr(0, comma);
                while (!entry.empty() && std::isspace(static_cast<unsigned char>(entry.front())))
                    entry.remove_prefix(1);
                while (!entry.empty() && std::isspace(static_cast<unsigned char>(entry.back())))
                    entry.remove_suffix(1);
                const auto set = std::ranges::find(kEvalPixelSets, entry, eval_pixel_set_name);
                if (set == kEvalPixelSets.end())
                    return invalid(entry.empty() ? std::string("empty entry") : std::format("unknown set '{}'", entry));
                if (std::ranges::find(sets, *set) != sets.end())
                    return invalid(std::format("'{}' is listed twice", entry));
                sets.push_back(*set);
                if (comma == std::string_view::npos)
                    return sets;
                rest.remove_prefix(comma + 1);
            }
        }

        nlohmann::json OptimizationParameters::to_json() const {
            nlohmann::json opt_json;
            write_registered_optimization_properties(opt_json, *this);
            opt_json["raster_backend"] = training_backend_descriptor(raster_backend()).wire_name;

            const auto canonical_strategy = canonical_strategy_name(strategy);
            opt_json["strategy"] = canonical_strategy.empty() ? strategy : std::string(canonical_strategy);

            // Older builds validate depth_loss_mode against {"ssi", "ssi-disparity", "ssi-depth"};
            // store a compatible fallback in depth_loss_mode and preserve "metric" in depth_loss_mode_v2.
            if (depth_loss_mode == "metric") {
                opt_json["depth_loss_mode"] = "ssi-depth";
                opt_json["depth_loss_mode_v2"] = "metric";
            }

            // Residue not represented by scalar registry properties.
            opt_json["image_count_scaler"] = image_count_scaler;
            opt_json["image_count_scaler_total"] = steps_scaler;
            if (fast_schedule)
                opt_json["fast_schedule"] = true;
            opt_json["eval_steps"] = eval_steps;
            opt_json["save_steps"] = save_steps;
            opt_json["enable_save_eval_images"] = enable_save_eval_images;
            opt_json["ppisp_sidecar_path"] = path_to_utf8(ppisp_sidecar_path);
            opt_json["bg_color"] = {bg_color[0], bg_color[1], bg_color[2]};
            if (!bg_image_path.empty())
                opt_json["bg_image_path"] = path_to_utf8(bg_image_path);
            if (!eval_mask.empty())
                opt_json["eval_mask"] = normalize_eval_mask(eval_mask);

            return opt_json;
        }

        TrainingBackendConflictDescriptor training_backend_conflict_descriptor(
            const TrainingBackendConflict conflict) {
            constexpr std::string_view backend = "3DGUT";
            constexpr std::string_view fallback_backend = "3DGS";
            switch (conflict) {
            case TrainingBackendConflict::IGSPlus:
                return {"igs_plus", backend, "IGS+", fallback_backend};
            case TrainingBackendConflict::MipFilter:
                return {"mip_filter", backend, "Mip Filter", fallback_backend};
            case TrainingBackendConflict::DepthSupervision:
                return {"depth_supervision", backend, "Depth Loss", fallback_backend};
            case TrainingBackendConflict::NormalSupervision:
                return {"normal_supervision", backend, "Normal Loss", fallback_backend};
            case TrainingBackendConflict::None:
                return {};
            }
            return {};
        }

        TrainingBackendConflict OptimizationParameters::backend_conflict() const {
            const auto& capabilities = training_backend_descriptor(raster_backend()).capabilities;
            if (is_training_feature_unsupported(capabilities.igs_plus) &&
                canonical_strategy_name(strategy) == kStrategyIGSPlus)
                return TrainingBackendConflict::IGSPlus;
            if (is_training_feature_unsupported(capabilities.mip_filter) && mip_filter)
                return TrainingBackendConflict::MipFilter;
            if (is_training_feature_unsupported(capabilities.depth_supervision) && use_depth_loss)
                return TrainingBackendConflict::DepthSupervision;
            if (is_training_feature_unsupported(capabilities.normal_supervision) && use_normal_loss)
                return TrainingBackendConflict::NormalSupervision;
            return TrainingBackendConflict::None;
        }

        std::string OptimizationParameters::backend_conflict_message() const {
            const auto descriptor = training_backend_conflict_descriptor(backend_conflict());
            if (descriptor.id.empty()) {
                return {};
            }
            return std::format(
                "{} cannot be used with {}. Change this setting or select {}.",
                descriptor.backend_name,
                descriptor.feature_name,
                descriptor.fallback_backend_name);
        }

        std::string OptimizationParameters::validate() const {
            const auto invalid_nonnegative = [](const float value, const std::string_view name) -> std::string {
                if (!std::isfinite(value) || value < 0.0f)
                    return std::format("{} must be finite and nonnegative (got {})", name, value);
                return {};
            };
            const auto invalid_probability = [](const float value, const std::string_view name) -> std::string {
                if (!std::isfinite(value) || value < 0.0f || value > 1.0f)
                    return std::format("{} must be finite and within [0, 1] (got {})", name, value);
                return {};
            };
            constexpr size_t MAX_ITERATION_VALUE = static_cast<size_t>(std::numeric_limits<int>::max());

            if (!is_valid_strategy_name(strategy))
                return std::format("strategy must be one of mcmc, mrnf, or igs+ (got '{}')", strategy);
            if (const auto sets = parse_eval_pixel_sets(eval_mask_report); !sets)
                return std::format("eval_mask_report must be a comma list of mask, unmasked and inverted ({}: '{}')",
                                   sets.error().user_message(), eval_mask_report);
            if (!(eval_mask_opacity > 0.0f && eval_mask_opacity <= 1.0f))
                return std::format("eval_mask_opacity must be greater than 0 and at most 1 (got {})", eval_mask_opacity);
            if (!eval_mask.empty() && !enable_eval)
                return "eval_mask requires evaluation to be enabled";
            // The mask file is checked where it is read, so settings stored in a project stay valid
            // when the file moves.
            if (is_eval_mask_box(eval_mask)) {
                if (!parse_eval_mask_box(eval_mask))
                    return std::format("eval_mask box must be bbox:x0,y0,z0,x1,y1,z1 with each minimum below its maximum (got '{}')", eval_mask);
            } else if (const auto file = eval_mask_splat_file(eval_mask)) {
                if (!utf8_to_path(std::string(*file)).is_absolute())
                    return std::format("eval_mask splat file must be an absolute path (got '{}')", eval_mask);
            } else if (const auto file = eval_mask_points_file(eval_mask)) {
                if (!utf8_to_path(std::string(*file)).is_absolute())
                    return std::format("eval_mask points file must be an absolute path (got '{}')", eval_mask);
            } else if (is_eval_mask_points(eval_mask)) {
                if (!parse_eval_mask_points(eval_mask))
                    return std::format("eval_mask points must be points or points:radius,close with whole radius 0..32 and close 0..64 (got '{}')", eval_mask);
            } else if (is_eval_mask_depth(eval_mask)) {
                if (!parse_eval_mask_depth(eval_mask))
                    return std::format("eval_mask depth range must be depth:near,far with 0 <= near < far (got '{}')", eval_mask);
            } else if (is_eval_mask_folder(eval_mask)) {
                if (!utf8_to_path(std::string(eval_mask_folder(eval_mask))).is_absolute())
                    return std::format("eval_mask folder must be an absolute path: {}", eval_mask);
            } else if (!eval_mask.empty() && !is_eval_mask_cropbox(eval_mask) && !utf8_to_path(eval_mask).is_absolute()) {
                return "eval_mask must be an absolute path";
            }
            if (iterations == 0 || iterations > MAX_ITERATION_VALUE)
                return std::format("iterations must be within [1, {}] (got {})", MAX_ITERATION_VALUE, iterations);
            for (const auto* steps : {&eval_steps, &save_steps}) {
                if (std::ranges::find(*steps, std::numeric_limits<size_t>::max()) != steps->end())
                    return "Evaluation and save steps must fit the supported step range";
            }
            if (refine_every == 0 || refine_every > MAX_ITERATION_VALUE)
                return std::format("refine_every must be within [1, {}] (got {})", MAX_ITERATION_VALUE, refine_every);
            if (morton_reorder_interval > MAX_ITERATION_VALUE)
                return std::format("morton_reorder_interval must be within [0, {}] (got {})",
                                   MAX_ITERATION_VALUE, morton_reorder_interval);
            if (reset_every == 0 || reset_every > MAX_ITERATION_VALUE)
                return std::format("reset_every must be within [1, {}] (got {})", MAX_ITERATION_VALUE, reset_every);
            if (sh_degree_interval == 0 || sh_degree_interval > MAX_ITERATION_VALUE)
                return std::format("sh_degree_interval must be within [1, {}] (got {})", MAX_ITERATION_VALUE, sh_degree_interval);
            if (start_refine > stop_refine)
                return std::format("start_refine must not exceed stop_refine ({} > {})", start_refine, stop_refine);
            if (start_refine > MAX_ITERATION_VALUE || stop_refine > MAX_ITERATION_VALUE ||
                grow_until_iter > MAX_ITERATION_VALUE)
                return "refinement iteration fields must fit in a signed int";
            if (max_cap < 0)
                return std::format("max_cap must be nonnegative (got {})", max_cap);
            if (sh_degree < 0 || sh_degree > 3)
                return std::format("sh_degree must be within [0, 3] (got {})", sh_degree);
            {
                if (popspa_target_count <= 0 || popspa_first_prune_count < 0 ||
                    (popspa_first_prune_count != 0 && popspa_first_prune_count < popspa_target_count))
                    return "POPSpa first prune count must be zero (auto) or at least the positive target count";
                if (popspa_sparsify_steps < 0 || popspa_refine_steps < 0 || popspa_projection_interval <= 0 || popspa_seed < 0)
                    return "POPSpa steps and seed must be nonnegative and projection interval positive";
                if (enable_sparsity && uint64_t(iterations) + uint64_t(popspa_sparsify_steps) + uint64_t(popspa_refine_steps) > MAX_ITERATION_VALUE)
                    return "iterations plus POPSpa steps must fit in a signed int";
                if (const auto error = invalid_nonnegative(popspa_rho, "popspa_rho"); !error.empty())
                    return error;
                if (const auto error = invalid_nonnegative(popspa_erank_weight, "popspa_erank_weight"); !error.empty())
                    return error;
                if (const auto error = invalid_nonnegative(popspa_thin_scale_weight, "popspa_thin_scale_weight"); !error.empty())
                    return error;
                if (const auto error = invalid_nonnegative(popspa_erank_epsilon, "popspa_erank_epsilon"); !error.empty())
                    return error;
                if (const auto error = invalid_nonnegative(popspa_means_lr, "popspa_means_lr"); !error.empty())
                    return error;
                if (const auto error = invalid_nonnegative(popspa_scales_lr, "popspa_scales_lr"); !error.empty())
                    return error;
                if (const auto error = invalid_nonnegative(popspa_opacities_lr, "popspa_opacities_lr"); !error.empty())
                    return error;
                if (const auto error = invalid_nonnegative(popspa_quaternions_lr, "popspa_quaternions_lr"); !error.empty())
                    return error;
                if (const auto error = invalid_nonnegative(popspa_sh0_lr, "popspa_sh0_lr"); !error.empty())
                    return error;
                if (const auto error = invalid_nonnegative(popspa_shn_lr, "popspa_shn_lr"); !error.empty())
                    return error;
                if (const auto error = invalid_probability(popspa_ssim_weight, "popspa_ssim_weight"); !error.empty())
                    return error;
                if (popspa_rho == 0.0f || popspa_erank_epsilon == 0.0f)
                    return "POPSpa rho and effective-rank epsilon must be positive";
            }
            if (init_num_pts <= 0)
                return std::format("init_num_pts must be positive (got {})", init_num_pts);
            if (!std::isfinite(init_extent) || init_extent <= 0.0f)
                return std::format("init_extent must be finite and positive (got {})", init_extent);
            if (!std::isfinite(init_origin_x) || !std::isfinite(init_origin_y) ||
                !std::isfinite(init_origin_z))
                return std::format("random initialization origin must be finite (got {}, {}, {})",
                                   init_origin_x, init_origin_y, init_origin_z);
            if (init_mesh_resolution < Mesh2SplatOptions::kMinResolution ||
                init_mesh_resolution > kMaxInitMeshResolution)
                return std::format("init_mesh_resolution must be within [{}, {}] (got {})",
                                   Mesh2SplatOptions::kMinResolution, kMaxInitMeshResolution, init_mesh_resolution);
            if (!std::isfinite(init_scaling) || init_scaling <= 0.0f)
                return std::format("init_scaling must be finite and positive (got {})", init_scaling);
            if (!std::isfinite(init_opacity) || init_opacity <= 0.0f || init_opacity >= 1.0f)
                return std::format("init_opacity must be finite and within (0, 1) (got {})", init_opacity);
            if (!std::isfinite(mask_opacity_penalty_power) || mask_opacity_penalty_power <= 0.0f)
                return std::format("mask_opacity_penalty_power must be finite and positive (got {})", mask_opacity_penalty_power);
            if (!std::isfinite(image_count_scaler) || image_count_scaler <= 0.f)
                return std::format("image_count_scaler must be finite and positive (got {})", image_count_scaler);
            if (!std::isfinite(steps_scaler))
                return std::format("steps_scaler must be finite (got {})", steps_scaler);
            if (!std::isfinite(max_screen_share))
                return std::format("max_screen_share must be finite (got {})", max_screen_share);
            if (ppisp_holdout_appearance != PPISPHoldoutAppearance::Mean && ppisp_holdout_appearance != PPISPHoldoutAppearance::Nearest)
                return "ppisp_holdout_appearance must be mean or nearest";
            if (!std::isfinite(densify_structure_weight) || densify_structure_weight < 0.0f || densify_structure_weight > 4.0f)
                return std::format("densify_structure_weight must be finite and within [0, 4] (got {})", densify_structure_weight);
            if (!std::isfinite(gradient_loss_weight) || gradient_loss_weight < 0.0f || gradient_loss_weight > 8.0f)
                return std::format("gradient_loss_weight must be finite and within [0, 8] (got {})", gradient_loss_weight);
            if (!std::isfinite(color_variance_weight) || color_variance_weight < 0.0f || color_variance_weight > 8.0f)
                return "color_variance_weight must be finite and within [0, 8]";
            if (color_variance_warmup_iters > MAX_ITERATION_VALUE)
                return "color_variance_warmup_iters must fit in a signed int";
            if (color_variance_weight > 0.0f) {
                if (color_variance_warmup_iters >= iterations)
                    return "color_variance_warmup_iters must be less than iterations when color variance is enabled";
                if (gut)
                    return "Color variance requires the FastGS training renderer (GUT is not supported)";
                if (mip_filter)
                    return "Color variance does not yet support mip filtering";
                if (mask_mode != MaskMode::None)
                    return "Color variance does not yet support masked training";
                if (enable_sparsity)
                    return "Color variance does not yet support POPSpa";
            }
            if (!std::isfinite(thin_structure_weight) || thin_structure_weight < 0.0f || thin_structure_weight > 4.0f)
                return std::format("thin_structure_weight must be finite and within [0, 4] (got {})", thin_structure_weight);
            if (!std::isfinite(late_lr_anneal) || late_lr_anneal <= 0.0f || late_lr_anneal > 1.0f)
                return std::format("late_lr_anneal must be finite and within (0, 1] (got {})", late_lr_anneal);
            if (!std::isfinite(scale_reg_decay_power) || scale_reg_decay_power < -1.0f)
                return std::format("scale_reg_decay_power must be finite and at least -1 (got {})", scale_reg_decay_power);
            if (perf_bench_warmup < 0)
                return std::format("perf_bench_warmup must be nonnegative (got {})", perf_bench_warmup);
            if (ppisp_warmup_steps < 0)
                return std::format("ppisp_warmup_steps must be nonnegative (got {})", ppisp_warmup_steps);
            if (debug_python && (debug_python_port <= 0 || debug_python_port > 65535))
                return std::format("debug_python_port must be within [1, 65535] (got {})", debug_python_port);

            const std::array nonnegative_fields{
                std::pair{"means_lr", means_lr},
                std::pair{"means_lr_end", means_lr_end},
                std::pair{"ray_depth_lr", ray_depth_lr},
                std::pair{"shs_lr", shs_lr},
                std::pair{"opacity_lr", opacity_lr},
                std::pair{"scaling_lr", scaling_lr},
                std::pair{"scaling_lr_end", scaling_lr_end},
                std::pair{"rotation_lr", rotation_lr},
                std::pair{"opacity_reg", opacity_reg},
                std::pair{"scale_reg", scale_reg},
                std::pair{"erank_reg", erank_reg},
                std::pair{"dc_reg", dc_reg},
                std::pair{"sh_rest_reg", sh_rest_reg},
                std::pair{"vis_opacity_entropy_reg", vis_opacity_entropy_reg},
                std::pair{"sky_nullspace_reg", sky_nullspace_reg},
                std::pair{"depth_coherence_reg", depth_coherence_reg},
                std::pair{"lidar_solid_opacity", lidar_solid_opacity},
                std::pair{"mask_opacity_penalty_weight", mask_opacity_penalty_weight},
                std::pair{"depth_loss_weight", depth_loss_weight},
                std::pair{"lidar_depth_weight", lidar_depth_weight},
                std::pair{"bilateral_grid_lr", bilateral_grid_lr},
                std::pair{"tv_loss_weight", tv_loss_weight},
                std::pair{"ppisp_lr", ppisp_lr},
                std::pair{"ppisp_reg_weight", ppisp_reg_weight},
                std::pair{"ppisp_controller_lr", ppisp_controller_lr},
                std::pair{"means_noise_weight", means_noise_weight},
                std::pair{"screen_share_penalty", screen_share_penalty},
            };
            for (const auto& [name, value] : nonnegative_fields) {
                const bool automatic_mrnf_value = is_mrnf_strategy(strategy) && value == -1.0f &&
                                                  (std::string_view{name} == "shs_lr");
                if (auto error = invalid_nonnegative(value, name);
                    !error.empty() && !automatic_mrnf_value)
                    return error;
            }

            const std::array probability_fields{
                std::pair{"lambda_dssim", lambda_dssim},
                std::pair{"min_opacity", min_opacity},
                std::pair{"cropbox_lr_scale", cropbox_lr_scale},
                std::pair{"cropbox_loss_weight", cropbox_loss_weight},
                std::pair{"cropbox_growth_inside", cropbox_growth_inside},
                std::pair{"mask_threshold", mask_threshold},
                std::pair{"prune_opacity", prune_opacity},
                std::pair{"grow_fraction", grow_fraction},
                std::pair{"opacity_decay", opacity_decay},
                std::pair{"scale_decay", scale_decay},
                std::pair{"bounds_percentile", bounds_percentile},
                std::pair{"normal_start_fraction", normal_start_fraction},
                std::pair{"normal_end_fraction", normal_end_fraction},
                std::pair{"lidar_depth_late_floor", lidar_depth_late_floor},
            };
            for (const auto& [name, value] : probability_fields) {
                const bool automatic_mrnf_value = is_mrnf_strategy(strategy) && value == -1.0f &&
                                                  (std::string_view{name} == "grow_fraction");
                if (auto error = invalid_probability(value, name);
                    !error.empty() && !automatic_mrnf_value)
                    return error;
            }
            for (size_t i = 0; i < bg_color.size(); ++i) {
                if (auto error = invalid_probability(bg_color[i], std::format("bg_color[{}]", i)); !error.empty())
                    return error;
            }

            if (bilateral_grid_X <= 0 || bilateral_grid_Y <= 0 || bilateral_grid_W <= 0)
                return std::format("bilateral grid dimensions must be positive (got {}x{}x{})",
                                   bilateral_grid_X, bilateral_grid_Y, bilateral_grid_W);
            const uint64_t bilateral_xy = static_cast<uint64_t>(bilateral_grid_X) * bilateral_grid_Y;
            if (bilateral_xy > static_cast<uint64_t>(std::numeric_limits<int>::max()) /
                                   static_cast<uint64_t>(bilateral_grid_W))
                return std::format("bilateral grid dimensions are too large ({}x{}x{})",
                                   bilateral_grid_X, bilateral_grid_Y, bilateral_grid_W);
            if (auto error = backend_conflict_message(); !error.empty())
                return error;
            if (gut && pose_opt)
                return "pose_opt requires FastGS and cannot be combined with GUT";
            if (use_exposure_correction &&
                (use_bilateral_grid || use_ppisp || ppisp_use_controller || ppisp_freeze_from_sidecar)) {
                return "use_exposure_correction cannot be combined with use_bilateral_grid, "
                       "use_ppisp, ppisp_use_controller, or ppisp_freeze_from_sidecar; "
                       "exposure correction replaces the standalone bilateral grid and PPISP options";
            }
            if (ppisp_freeze_from_sidecar && !use_ppisp)
                return "PPISP sidecar freeze requires PPISP enabled";
            if (depth_loss_mode != "ssi" && depth_loss_mode != "ssi-disparity" &&
                depth_loss_mode != "ssi-depth" && depth_loss_mode != "metric")
                return "depth_loss_mode must be 'ssi', 'ssi-disparity', 'ssi-depth', or 'metric'";
            if (!is_valid_training_profile_name(training_profile))
                return std::format("training_profile must be 'sfm' or 'lidar' (got '{}')", training_profile);
            if (!is_valid_training_schedule_name(training_schedule))
                return std::format("training_schedule must be 'fast' or 'linear' (got '{}')", training_schedule);
            if (!std::isfinite(flat_init_ratio) || flat_init_ratio <= 0.0f || flat_init_ratio > 1.0f)
                return std::format("flat_init_ratio must be in (0, 1] (got {})", flat_init_ratio);
            if (!std::isfinite(flat_init_tangent_scale) || flat_init_tangent_scale <= 0.0f)
                return std::format("flat_init_tangent_scale must be positive (got {})", flat_init_tangent_scale);
            if (!std::isfinite(max_flatness_ratio) || max_flatness_ratio < 0.0f || max_flatness_ratio >= 1.0f)
                return std::format("max_flatness_ratio must be in [0, 1) (got {})", max_flatness_ratio);
            if (!std::isfinite(max_elongation_ratio) || max_elongation_ratio < 0.0f || max_elongation_ratio > 100.0f)
                return std::format("max_elongation_ratio must be in [0, 100] (<= 1 disables, got {})", max_elongation_ratio);
            if (normal_loss_space != NormalLossSpace::Auto &&
                normal_loss_space != NormalLossSpace::CameraOpenCV &&
                normal_loss_space != NormalLossSpace::CameraOpenGL &&
                normal_loss_space != NormalLossSpace::World)
                return "normal_loss_space must be 'auto', 'camera-opencv', 'camera-opengl', or 'world'";
            if (eval_space != EvalSpace::Distorted && eval_space != EvalSpace::Undistorted)
                return "eval_space must be 'distorted' or 'undistorted'";
            if (eval_bit_depth != EvalBitDepth::Auto && eval_bit_depth != EvalBitDepth::Eight &&
                eval_bit_depth != EvalBitDepth::Sixteen && eval_bit_depth != EvalBitDepth::Float)
                return "eval_bit_depth must be 'auto', '8', '16' or 'float'";
            if (normal_start_fraction > normal_end_fraction)
                return std::format(
                    "normal_start_fraction must not exceed normal_end_fraction ({} > {})",
                    normal_start_fraction, normal_end_fraction);
            if (!std::isfinite(normal_prior_depth_weight) ||
                (normal_prior_depth_weight < 0.0f && normal_prior_depth_weight != -1.0f))
                return std::format(
                    "normal_prior_depth_weight must be -1 (profile auto) or nonnegative (got {})",
                    normal_prior_depth_weight);
            return {};
        }

        std::optional<std::string> TrainingParameters::mrnf_iteration_warning() const {
            const auto& opt = optimization;
            if (!cli_iterations_set || !is_mrnf_strategy(opt.strategy) ||
                opt.iterations >= opt.stop_refine || opt.start_refine >= opt.stop_refine)
                return std::nullopt;
            return std::format("--iter {} ends before MRNF's refinement cutoff. The configured growth cutoff is {} "
                               "and refinement cutoff is {}. Use --steps-scaler to scale the whole schedule.",
                               opt.iterations, opt.grow_until_iter, opt.stop_refine);
        }

        std::span<const TemporalCalibrationProperty> temporal_calibration_properties() {
            static constexpr std::array fields{
                TemporalCalibrationProperty{"calibration_correction", &OptimizationParameters::calibration_correction},
                TemporalCalibrationProperty{"use_exposure_correction", &OptimizationParameters::use_exposure_correction}};
            return fields;
        }

        void TrainingParameters::apply_temporal_defaults() {
            // Clips train on the classic schedule.
            if (optimization.fast_schedule)
                optimization.apply_classic_mrnf_schedule_defaults();
            for (const auto& [id, field] : temporal_calibration_properties()) {
                if (!overrides.has_optimization_key(id))
                    optimization.*field = false;
            }
        }

        std::string TrainingParameters::validate_temporal_options() const {
            const auto strategy = canonical_strategy_name(optimization.strategy);
            if (strategy != kStrategyMRNF && strategy != kStrategyMCMC && strategy != kStrategyIGSPlus)
                return "Temporal training requires MRNF, MCMC or IGS+";
            if (auto error = optimization.backend_conflict_message(); !error.empty())
                return error;
            if (dataset_project || init_path || cropbox || optimization.random || !add_splat_paths.empty())
                return "Temporal training requires observed seed points from the capture manifest without custom initialization or cropbox";
            if (optimization.enable_eval || optimization.enable_sparsity ||
                !dataset.timelapse_images.empty())
                return "Temporal training requires evaluation, sparsity, PPISP controller and timelapse to be disabled";
            if (optimization.bg_mode == BackgroundMode::Skysphere)
                return "Temporal training does not support a learned skysphere background";
            if (optimization.use_depth_loss)
                return "Temporal training does not support depth supervision";
            if (optimization.session_colors || optimization.colors_only || dataset.capture_day)
                return "Temporal training requires all capture times and joint geometry and appearance optimization";
            if (optimization.calibration_correction || optimization.pose_opt || optimization.undistort ||
                optimization.bilateral_grid_active() || optimization.ppisp_active())
                return "Temporal training requires fixed calibration and appearance settings";
            if (std::ranges::any_of(export_formats, [](const auto format) { return format != OutputFormat::PLY; }))
                return "Temporal training supports PLY as its optional splat export format";
            return {};
        }

        std::string TrainingParameters::validate() const {
            if (auto error = optimization.validate(); !error.empty()) {
                return error;
            }
            if (auto error = dataset.validate(); !error.empty()) {
                return error;
            }
            if (temporal_training) {
                if (auto error = validate_temporal_options(); !error.empty())
                    return error;
            }
            const auto valid_port = [](const int port) { return port == -1 || (port > 0 && port <= 65535); };
            if (!valid_port(server.tcp_server_connection_port))
                return std::format("tcp_server_connection_port must be -1 or within [1, 65535] (got {})",
                                   server.tcp_server_connection_port);
            if (!valid_port(server.tcp_broadcast_connection_port))
                return std::format("tcp_broadcast_connection_port must be -1 or within [1, 65535] (got {})",
                                   server.tcp_broadcast_connection_port);
            if (mcp_port && (*mcp_port < 1 || *mcp_port > 65535))
                return std::format("mcp_port must be within [1, 65535] (got {})", *mcp_port);
            if (render_path) {
                if (render_path->width <= 0 || render_path->height <= 0 ||
                    (render_path->width % 2) != 0 || (render_path->height % 2) != 0)
                    return std::format("render dimensions must be positive and even (got {}x{})",
                                       render_path->width, render_path->height);
                if (render_path->width > std::numeric_limits<int>::max() / render_path->height)
                    return std::format("render pixel count exceeds signed-int limits (got {}x{})",
                                       render_path->width, render_path->height);
                if (render_path->fps <= 0)
                    return std::format("render fps must be positive (got {})", render_path->fps);
                if (render_path->crf < 0 || render_path->crf > 51)
                    return std::format("render crf must be within [0, 51] (got {})", render_path->crf);
            }
            if (!std::isfinite(freeze_lr_scale) || freeze_lr_scale < 0.0f || freeze_lr_scale > 1.0f) {
                return std::format("freeze_lr_scale must be within [0, 1] (got {})", freeze_lr_scale);
            }
            if (!add_splat_paths.empty()) {
                if (!add_splats_applied &&
                    (resume_checkpoint.has_value() ||
                     resume_project.has_value() ||
                     project_path.has_value())) {
                    return "--add-splat cannot be used together with --resume";
                }
                if (!add_splat_freeze.empty() && add_splat_freeze.size() != add_splat_paths.size()) {
                    return "--add-splat freeze metadata is inconsistent";
                }
                for (const auto& path : add_splat_paths) {
                    if (path.empty()) {
                        return "--add-splat path cannot be empty";
                    }
                    if (!add_splats_applied && !lfs::core::native_fs::exists(path)) {
                        return std::format("Added splat does not exist: '{}'",
                                           lfs::core::path_to_utf8(path));
                    }
                }
            }
            if (resume_checkpoint && resume_project) {
                return "Only one resume source may be active";
            }
            if (project_path &&
                (resume_checkpoint || resume_project)) {
                return "A project path and --resume are mutually exclusive";
            }
            if (dataset_project &&
                (resume_checkpoint || resume_project)) {
                return "--data-path project.licht and --resume are mutually exclusive";
            }
            if (project_path) {
                auto extension = lfs::core::path_to_utf8(project_path->extension());
                std::ranges::transform(
                    extension, extension.begin(),
                    [](const unsigned char character) {
                        return static_cast<char>(
                            std::tolower(character));
                    });
                if (extension != ".licht") {
                    return "The project path must reference a .licht file";
                }
                if (!lfs::core::project::isPublishedLichtPath(*project_path)) {
                    return lfs::core::project::unpublishedLichtUserMessage(
                        *project_path);
                }
            }
            if (resume_project) {
                auto resume_extension = lfs::core::path_to_utf8(resume_project->extension());
                std::ranges::transform(
                    resume_extension, resume_extension.begin(),
                    [](const unsigned char character) {
                        return static_cast<char>(
                            std::tolower(character));
                    });
                if (resume_extension != ".licht") {
                    return "The resume project must reference a .licht file";
                }
                if (!lfs::core::project::isPublishedLichtPath(*resume_project)) {
                    return lfs::core::project::unpublishedLichtUserMessage(
                        *resume_project);
                }
            }
            if (std::ranges::contains(save_project_at_iteration, size_t{0})) {
                return "--save-project-at-iter must be positive";
            }
            const auto project_snapshot_limit = optimization.enable_sparsity
                                                    ? static_cast<size_t>(optimization.resolved_total_iterations())
                                                    : optimization.iterations;
            if (!save_project_at_iteration.empty() &&
                std::ranges::max(save_project_at_iteration) > project_snapshot_limit) {
                return "--save-project-at-iter cannot exceed the training iteration limit";
            }
            if (save_project_at_iteration.empty() &&
                !save_project_path.empty()) {
                return "--save-project-path requires --save-project-at-iter";
            }
            if (save_project_at_iteration.size() > 1 && save_project_path.empty()) {
                return "Several --save-project-at-iter iterations require --save-project-path";
            }
            if (!save_project_path.empty() &&
                save_project_path.extension() != ".licht") {
                return "--save-project-path must end in .licht";
            }
            if (optimization.ppisp_freeze_from_sidecar &&
                !resume_checkpoint.has_value() && !resume_project.has_value()) {
                if (optimization.ppisp_sidecar_path.empty()) {
                    return "PPISP sidecar freeze requires a sidecar path";
                }
                if (!lfs::core::native_fs::exists(optimization.ppisp_sidecar_path)) {
                    return std::format("PPISP sidecar does not exist: '{}'",
                                       lfs::core::path_to_utf8(optimization.ppisp_sidecar_path));
                }
            }
            return {};
        }

        std::optional<CameraMaskSpec> parse_camera_mask_spec(const std::string_view text) {
            if (text.empty())
                return std::nullopt;
            const auto colon = text.find(':');
            const bool windows_drive =
                colon == 1 && std::isalpha(static_cast<unsigned char>(text[0])) && text.size() >= 3 &&
                (text[2] == '\\' || text[2] == '/');
            if (colon == std::string_view::npos || windows_drive)
                return CameraMaskSpec{.camera = {}, .file = utf8_to_path(std::string(text))};
            const auto camera = text.substr(0, colon);
            const auto file = text.substr(colon + 1);
            if (camera.empty() || file.empty() || camera == "." || camera == ".." ||
                camera.find('/') != std::string_view::npos || camera.find('\\') != std::string_view::npos)
                return std::nullopt;
            return CameraMaskSpec{.camera = std::string(camera), .file = utf8_to_path(std::string(file))};
        }

        std::string resolve_camera_mask_mode(TrainingParameters& params, const bool mask_mode_explicitly_set) {
            if (params.dataset.camera_masks.empty())
                return {};
            if (params.optimization.mask_mode == MaskMode::None) {
                if (mask_mode_explicitly_set)
                    return "--camera-mask cannot be combined with --mask-mode none";
                params.optimization.mask_mode = MaskMode::Ignore;
            }
            return {};
        }

        std::string DatasetConfig::validate() const {
            // Exports go to output_path / output_name, so the name must stay inside it.
            if (const auto name = lfs::core::utf8_to_path(output_name);
                output_name == "." || name.has_root_path() || name.has_root_name() ||
                std::ranges::any_of(name, [](const auto& part) { return part == ".."; })) {
                return "output-name must stay inside the output path (no absolute paths or '..')";
            }
            if (resize_factor != -1 && resize_factor < 1)
                return std::format("resize_factor must be -1 or positive (got {})", resize_factor);
            if (test_every <= 0)
                return std::format("test_every must be positive (got {})", test_every);
            if (timelapse_every <= 0)
                return std::format("timelapse_every must be positive (got {})", timelapse_every);
            if (max_width < 0)
                return std::format("max_width must be nonnegative (got {})", max_width);
            if (min_track_length < 0)
                return std::format("min_track_length must be nonnegative (got {})", min_track_length);
            if (dataloader_seed < 0)
                return std::format("dataloader_seed must be nonnegative (got {})", dataloader_seed);
            if (!std::isfinite(mask_threshold) || mask_threshold < 0.0f || mask_threshold > 1.0f)
                return std::format("dataset mask_threshold must be finite and within [0, 1] (got {})", mask_threshold);
            if (!std::isfinite(loading_params.min_cpu_free_memory_ratio) ||
                loading_params.min_cpu_free_memory_ratio < 0.0f ||
                loading_params.min_cpu_free_memory_ratio > 1.0f)
                return std::format("min_cpu_free_memory_ratio must be finite and within [0, 1] (got {})",
                                   loading_params.min_cpu_free_memory_ratio);
            if (!std::isfinite(loading_params.min_cpu_free_GB) || loading_params.min_cpu_free_GB < 0.0f)
                return std::format("min_cpu_free_GB must be finite and nonnegative (got {})",
                                   loading_params.min_cpu_free_GB);
            if (loading_params.print_status_freq_num <= 0)
                return std::format("print_status_freq_num must be positive (got {})",
                                   loading_params.print_status_freq_num);
            const auto& sharpen = loading_params.sharpen;
            if (!std::isfinite(sharpen.amount) || sharpen.amount < 0.0f || sharpen.amount > kMaxSharpenAmount)
                return std::format("sharpen_amount must be finite and within [0, {}] (got {})", kMaxSharpenAmount,
                                   sharpen.amount);
            if (!std::isfinite(sharpen.radius) || sharpen.radius < kMinSharpenRadius || sharpen.radius > kMaxSharpenRadius)
                return std::format("sharpen_radius must be finite and within [{}, {}] (got {})", kMinSharpenRadius,
                                   kMaxSharpenRadius, sharpen.radius);
            if (!std::isfinite(sharpen.threshold) || sharpen.threshold < 0.0f || sharpen.threshold > 1.0f)
                return std::format("sharpen_threshold must be finite and within [0, 1] (got {})", sharpen.threshold);
            return {};
        }

        std::string DatasetConfig::output_stem() const {
            constexpr std::array kNamedFormats{OutputFormat::PLY, OutputFormat::SOG, OutputFormat::SSOG,
                                               OutputFormat::SPZ, OutputFormat::GLB, OutputFormat::HTML,
                                               OutputFormat::USD, OutputFormat::USDA, OutputFormat::USDC,
                                               OutputFormat::RAD};
            const auto name = lfs::core::utf8_to_path(output_name);
            const bool names_a_file_type =
                lfs::core::has_extension(name, ".licht") ||
                std::ranges::any_of(kNamedFormats, [&](const OutputFormat format) {
                    return lfs::core::has_extension(name, output_format_extension(format));
                });
            if (!names_a_file_type)
                return output_name;
            return lfs::core::path_to_utf8(std::filesystem::path(name).replace_extension());
        }

        std::filesystem::path DatasetConfig::project_file() const {
            const auto stem = output_stem();
            return output_path / (stem.empty() ? std::filesystem::path("project.licht")
                                               : lfs::core::utf8_to_path(stem + ".licht"));
        }

        OptimizationParameters OptimizationParameters::mcmc_defaults() {
            auto p = OptimizationParameters{};
            p.strategy = std::string(kStrategyMCMC);
            p.training_schedule = std::string(kTrainingScheduleLinear);
            return p;
        }

        OptimizationParameters OptimizationParameters::mrnf_defaults() {
            auto p = OptimizationParameters{};
            p.strategy = std::string(kStrategyMRNF);
            p.training_schedule = std::string(kTrainingScheduleFast);
            p.use_exposure_correction = true;
            p.refine_every = 200;
            p.start_refine = 0;
            p.stop_refine = 28'500;
            p.grow_until_iter = 27'500;
            p.max_cap = 5'000'000;
            p.grow_fraction = -1.0f;
            p.shs_lr = -1.0f;
            p.thin_structure_weight = 0.5f;
            p.gradient_loss_weight = 1.8f;
            p.opacity_decay_rendered_only = true;
            p.densify_structure_weight = 1.0f;
            p.min_opacity = 1.0f / 255.0f;
            p.means_lr_end = 2e-7f;
            p.opacity_lr = 0.025f;
            p.scaling_lr_end = 5e-3f;
            p.late_lr_anneal = 0.05f;
            p.lambda_dssim = 0.22f;
            p.max_screen_share = 0.586511f;
            p.screen_share_penalty = 0.847085f;
            p.means_lr = 2.17871e-5f;
            p.refine_every = 163;
            p.scaling_lr = 0.00828016f;
            p.rotation_lr = 0.0015f;
            p.opacity_reg = 0.0f;
            p.scale_reg = 0.01f;
            p.scale_reg_decay_power = 0.4f;
            p.erank_reg = 0.001f;
            p.max_elongation_ratio = 25.0f;
            p.dc_reg = 0.001f;
            p.sh_rest_reg = 0.375f;
            p.vis_opacity_entropy_reg = 0.9f;
            p.sky_nullspace_reg = 0.025f;
            p.depth_coherence_reg = 0.05f;
            p.use_error_map = true;
            p.use_edge_map = true;
            p.sh_degree_interval = 1; // every SH degree from the first steps
            return p;
        }

        OptimizationParameters OptimizationParameters::igs_plus_defaults() {
            auto p = OptimizationParameters{};
            p.strategy = "igs+";
            p.training_schedule = std::string(kTrainingScheduleLinear);
            p.means_lr = 0.000016f;
            p.shs_lr = 0.005f;
            p.scaling_lr = 0.02f;
            p.rotation_lr = 0.0015f;
            p.stop_refine = 15'000;
            p.refine_every = 500;
            p.opacity_reg = 0.0f;
            p.scale_reg = 0.0f;
            p.init_opacity = 0.1f;
            p.init_scaling = 0.1f;
            p.max_cap = 4'000'000;
            p.tv_loss_weight = 5.0f;
            return p;
        }

        OptimizationParameters OptimizationParameters::defaults_for_strategy(const std::string_view strategy) {
            const auto canonical_strategy = canonical_strategy_name(strategy);
            if (canonical_strategy == kStrategyMCMC)
                return mcmc_defaults();
            if (canonical_strategy == kStrategyIGSPlus)
                return igs_plus_defaults();
            return mrnf_defaults();
        }

        OptimizationParameters OptimizationParameters::lidar_defaults(const std::string_view strategy) {
            auto p = defaults_for_strategy(strategy);
            p.apply_training_profile(kTrainingProfileLidar);
            return p;
        }

        void OptimizationParameters::apply_training_profile(const std::string_view profile) {
            const auto canonical = canonical_training_profile_name(profile);
            const auto base = defaults_for_strategy(strategy);
            const bool is_mrnf = canonical_strategy_name(strategy) == kStrategyMRNF;
            const float active_scale =
                (std::isfinite(steps_scaler) && steps_scaler > 0.0f) ? steps_scaler : 1.0f;
            const auto scale_step = [active_scale](const size_t value, const size_t minimum) -> size_t {
                if (active_scale == 1.0f)
                    return std::max(value, minimum);
                const float product = static_cast<float>(value) * active_scale;
                if (!std::isfinite(product) || product <= 0.0f)
                    return minimum;
                if (product >= 0x1p63f)
                    return std::numeric_limits<size_t>::max();
                return std::max(static_cast<size_t>(std::llround(product)), minimum);
            };
            if (canonical == kTrainingProfileLidar) {
                training_profile = std::string(kTrainingProfileLidar);
                gut = false;
                undistort = false;
                bg_mode = BackgroundMode::Skysphere;
                bg_modulation = false;
                flat_init = true;
                flat_init_ratio = 0.06f;
                flat_init_tangent_scale = 1.0f;
                max_flatness_ratio = 0.08f;
                max_elongation_ratio = is_mrnf ? 5.0f : base.max_elongation_ratio;
                init_opacity = base.init_opacity;
                opacity_decay = base.opacity_decay;
                scale_decay = base.scale_decay;
                scale_reg = base.scale_reg;
                means_noise_weight = is_mrnf ? 6.0f : 0.0f;
                means_lr = base.means_lr;
                means_lr_end = base.means_lr_end;
                rotation_lr = base.rotation_lr;
                sh_degree = base.sh_degree;
                sh_rest_reg = base.sh_rest_reg;
                vis_opacity_entropy_reg = 0.95f;
                sky_nullspace_reg = 0.03f;
                depth_coherence_reg = 0.06f;
                lidar_solid_field = true;
                lidar_solid_opacity = 0.35f;
                sh_degree_interval = scale_step(base.sh_degree_interval, 1);
                grow_fraction = is_mrnf ? -1.0f : base.grow_fraction;
                thin_structure_weight = base.thin_structure_weight;
                start_refine = scale_step(0, 0);
                use_lidar_priors = true;
                use_depth_loss = true;
                depth_loss_mode = "metric";
                depth_loss_weight = 0.08f;
                depth_auto_generate = false;
                surface_consistent_depth = true;
                lidar_depth_weight = 4.0e-4f;
                lidar_depth_late_floor = 0.15f;
                use_normal_loss = true;
                normal_auto_generate = false;
                normal_loss_weight = 0.012f;
                normal_prior_depth_weight = -1.0f;
                normal_consistency_weight = 0.002f;
                normal_flatten_weight = 0.0f;
                normal_start_fraction = 0.05f;
                normal_end_fraction = 0.45f;
                normal_loss_space = NormalLossSpace::CameraOpenCV;
                use_exposure_correction = true;
            } else {
                training_profile = std::string(kTrainingProfileSfm);
                gut = base.gut;
                undistort = base.undistort;
                bg_mode = base.bg_mode;
                bg_modulation = (bg_mode == BackgroundMode::Modulation);
                flat_init = base.flat_init;
                flat_init_ratio = base.flat_init_ratio;
                flat_init_tangent_scale = base.flat_init_tangent_scale;
                max_flatness_ratio = base.max_flatness_ratio;
                max_elongation_ratio = base.max_elongation_ratio;
                init_opacity = base.init_opacity;
                opacity_decay = base.opacity_decay;
                scale_decay = base.scale_decay;
                scale_reg = base.scale_reg;
                means_noise_weight = base.means_noise_weight;
                means_lr = base.means_lr;
                means_lr_end = base.means_lr_end;
                rotation_lr = base.rotation_lr;
                sh_degree = base.sh_degree;
                sh_rest_reg = base.sh_rest_reg;
                vis_opacity_entropy_reg = base.vis_opacity_entropy_reg;
                sky_nullspace_reg = base.sky_nullspace_reg;
                depth_coherence_reg = base.depth_coherence_reg;
                lidar_solid_field = base.lidar_solid_field;
                lidar_solid_opacity = base.lidar_solid_opacity;
                sh_degree_interval = scale_step(base.sh_degree_interval, 1);
                grow_fraction = base.grow_fraction;
                thin_structure_weight = base.thin_structure_weight;
                start_refine = scale_step(base.start_refine, 0);
                use_lidar_priors = base.use_lidar_priors;
                use_depth_loss = base.use_depth_loss;
                depth_loss_mode = base.depth_loss_mode;
                depth_loss_weight = base.depth_loss_weight;
                depth_auto_generate = base.depth_auto_generate;
                surface_consistent_depth = base.surface_consistent_depth;
                lidar_depth_weight = base.lidar_depth_weight;
                lidar_depth_late_floor = base.lidar_depth_late_floor;
                use_normal_loss = base.use_normal_loss;
                normal_auto_generate = base.normal_auto_generate;
                normal_loss_weight = base.normal_loss_weight;
                normal_prior_depth_weight = base.normal_prior_depth_weight;
                normal_consistency_weight = base.normal_consistency_weight;
                normal_flatten_weight = base.normal_flatten_weight;
                normal_start_fraction = base.normal_start_fraction;
                normal_end_fraction = base.normal_end_fraction;
                normal_loss_space = base.normal_loss_space;
                use_exposure_correction = base.use_exposure_correction;
            }
        }

        namespace {
            // The schedule behind stored steps that name none.
            std::string_view stored_steps_schedule(const OptimizationParameters& params) {
                return params.fast_schedule ? kTrainingScheduleFast : kTrainingScheduleLinear;
            }

            // The strategy's defaults with every stored value applied.
            OptimizationParameters optimization_from_json(const nlohmann::json& json) {
                OptimizationParameters params;
                if (json.contains("strategy")) {
                    const auto strategy = json.at("strategy").get<std::string>();
                    if (const auto canonical = canonical_strategy_name(strategy); !canonical.empty()) {
                        params = OptimizationParameters::defaults_for_strategy(canonical);
                    } else {
                        LOG_WARN("Invalid strategy '{}' in JSON, using default", strategy);
                    }
                }
                if (json.contains("training_profile") && json.at("training_profile").is_string()) {
                    const auto profile = json.at("training_profile").get<std::string>();
                    if (const auto canonical = canonical_training_profile_name(profile); !canonical.empty()) {
                        params.apply_training_profile(canonical);
                    } else {
                        LOG_WARN("Invalid training_profile '{}' in JSON, using default", profile);
                    }
                }
                apply_optimization_json_overlay(params, json, false);
                // Versions up to 0.5.5 store no choice; their steps are linear and stay so.
                if (!json.contains("training_schedule"))
                    params.training_schedule = std::string(stored_steps_schedule(params));
                params.eval_mask = normalize_eval_mask(params.eval_mask);
                // Legacy GUI saves recorded the image factor in steps_scaler.
                if (!stored_image_count_scaler(json, params.steps_scaler))
                    params.image_count_scaler = params.steps_scaler > 0.f ? params.steps_scaler : 1.f;
                return params;
            }
        } // namespace

        OptimizationParameters OptimizationParameters::from_json(const nlohmann::json& json) {
            auto params = optimization_from_json(json);
            // Parameters stored without this key were saved by a build that had no calibration correction, so the run
            // they belong to trained without it and keeps it off when resumed.
            if (!json.contains("calibration_correction"))
                params.calibration_correction = false;
            // Parameters stored without this key were saved before elongation capping existed; keep it off on
            // resume and evaluation so older MRNF projects are not silently mutated.
            if (!json.contains("max_elongation_ratio"))
                params.max_elongation_ratio = 0.0f;
            // An unknown name must not keep a saved run from opening. Parameter files are rejected by validate().
            if (!is_valid_training_schedule_name(params.training_schedule))
                params.training_schedule = std::string(stored_steps_schedule(params));
            return params;
        }

        bool ExplicitTrainingOverrides::has_optimization_key(const std::string_view key) const {
            return overlay_has_key(optimization_json, key);
        }

        bool ExplicitTrainingOverrides::has_dataset_key(const std::string_view key) const {
            return overlay_has_key(dataset_json, key);
        }

        void merge_explicit_json_overlay(std::string& dst_json, const std::string_view src_json) {
            if (src_json.empty())
                return;
            auto src = parse_overlay_object(src_json);
            if (src.empty())
                return;
            auto dst = parse_overlay_object(dst_json);
            for (auto it = src.begin(); it != src.end(); ++it)
                dst[it.key()] = it.value();
            dst_json = dst.dump();
        }

        void apply_explicit_training_overrides(
            TrainingParameters& target,
            const ExplicitTrainingOverrides& overrides) {
            if (!overrides.optimization_json.empty())
                apply_optimization_json_overlay(
                    target.optimization,
                    parse_overlay_object(overrides.optimization_json),
                    true);
            if (!overrides.dataset_json.empty())
                apply_dataset_json_overlay(
                    target.dataset, parse_overlay_object(overrides.dataset_json));
        }

        std::expected<OptimizationParameters, std::string> read_optim_params_from_json(
            const std::filesystem::path& path,
            ExplicitTrainingOverrides& captured_overrides) {
            auto json_result = read_json_file(path);
            if (!json_result) {
                return std::unexpected(json_result.error());
            }

            const auto& json = *json_result;
            const auto& opt_json = json.contains("optimization") ? json["optimization"] : json;

            try {
                if (!opt_json.is_object())
                    return std::unexpected("Optimization parameters must be a JSON object");
                if (const auto error = validate_optimization_json_types(opt_json))
                    return std::unexpected("Error parsing optimization parameters: " + *error);
                if (const auto error = validate_registered_optimization_enums(opt_json))
                    return std::unexpected("Error parsing optimization parameters: " + *error);
                if (json.contains("dataset")) {
                    if (!json["dataset"].is_object())
                        return std::unexpected("Dataset parameters must be a JSON object");
                    if (const auto error = validate_dataset_json_types(json["dataset"]))
                        return std::unexpected(*error);
                }
                if (json.contains("server")) {
                    if (!json["server"].is_object())
                        return std::unexpected("Server parameters must be a JSON object");
                    if (const auto error = validate_server_json_types(json["server"]))
                        return std::unexpected(*error);
                }

                // A parameter file is no saved run: a key it leaves out takes the strategy's default.
                auto params = optimization_from_json(opt_json);
                if (auto error = params.validate(); !error.empty())
                    return std::unexpected("Invalid optimization parameters: " + error);
                if (opt_json.is_object() && !opt_json.empty())
                    captured_overrides.optimization_json = opt_json.dump();
                if (json.contains("dataset") && json["dataset"].is_object() &&
                    !json["dataset"].empty()) {
                    captured_overrides.dataset_json = json["dataset"].dump();
                }
                return params;
            } catch (const std::exception& e) {
                return std::unexpected(std::format("Error parsing optimization parameters: {}", e.what()));
            }
        }

        std::expected<OptimizationParameters, std::string> read_optim_params_from_json(const std::filesystem::path& path) {
            ExplicitTrainingOverrides unused;
            return read_optim_params_from_json(path, unused);
        }

        std::expected<TrainingParameters, lfs::Error> read_training_parameters_from_json(
            const std::filesystem::path& path,
            const TrainingParameters& defaults) {
            auto json_result = read_config_json(path);
            if (!json_result) {
                return std::unexpected(std::move(json_result.error()));
            }

            const auto& json = *json_result;
            const auto& opt_json = json.contains("optimization") ? json["optimization"] : json;
            if (!opt_json.is_object()) {
                return std::unexpected(config_import_error("Optimization parameters must be a JSON object", path));
            }

            try {
                if (const auto error = validate_optimization_json_types(opt_json)) {
                    return std::unexpected(config_import_error(*error, path));
                }
                if (const auto error = validate_registered_optimization_enums(opt_json)) {
                    return std::unexpected(config_import_error(*error, path));
                }

                TrainingParameters params = defaults;
                params.optimization = OptimizationParameters::mrnf_defaults();
                if (opt_json.contains("strategy")) {
                    const auto strategy = opt_json.at("strategy").get<std::string>();
                    const auto canonical = canonical_strategy_name(strategy);
                    if (!canonical.empty()) {
                        params.optimization = OptimizationParameters::defaults_for_strategy(canonical);
                    }
                }
                apply_optimization_json_overlay(params.optimization, opt_json, true);
                // Records the keys the file sets, so callers can tell them from defaults.
                params.overrides.optimization_json = opt_json.dump();
                if (!opt_json.contains("training_schedule") && sets_step_values(opt_json))
                    params.optimization.training_schedule = std::string(stored_steps_schedule(params.optimization));
                if (params.temporal_training)
                    params.apply_temporal_defaults();

                if (json.contains("dataset")) {
                    if (!json["dataset"].is_object()) {
                        return std::unexpected(config_import_error("Dataset parameters must be a JSON object", path));
                    }
                    if (const auto error = validate_dataset_json_types(json["dataset"])) {
                        return std::unexpected(config_import_error(*error, path));
                    }
                    apply_dataset_json_overlay(params.dataset, json["dataset"]);
                }
                if (json.contains("server")) {
                    if (!json["server"].is_object()) {
                        return std::unexpected(config_import_error("Server parameters must be a JSON object", path));
                    }
                    const auto& server_json = json["server"];
                    if (server_json.contains("tcp_server_connection_port")) {
                        if (!is_json_integer(server_json["tcp_server_connection_port"]) ||
                            server_json["tcp_server_connection_port"].get<long double>() < std::numeric_limits<int>::min() ||
                            server_json["tcp_server_connection_port"].get<long double>() > std::numeric_limits<int>::max()) {
                            return std::unexpected(config_import_error(
                                "Invalid type for server field 'tcp_server_connection_port'; expected integer", path));
                        }
                        params.server.tcp_server_connection_port =
                            server_json["tcp_server_connection_port"].get<int>();
                    }
                    if (server_json.contains("tcp_broadcast_connection_port")) {
                        if (!is_json_integer(server_json["tcp_broadcast_connection_port"]) ||
                            server_json["tcp_broadcast_connection_port"].get<long double>() < std::numeric_limits<int>::min() ||
                            server_json["tcp_broadcast_connection_port"].get<long double>() > std::numeric_limits<int>::max()) {
                            return std::unexpected(config_import_error(
                                "Invalid type for server field 'tcp_broadcast_connection_port'; expected integer", path));
                        }
                        params.server.tcp_broadcast_connection_port =
                            server_json["tcp_broadcast_connection_port"].get<int>();
                    }
                    if (server_json.contains("tcp_connection")) {
                        if (!server_json["tcp_connection"].is_boolean()) {
                            return std::unexpected(config_import_error(
                                "Invalid type for server field 'tcp_connection'; expected boolean", path));
                        }
                        params.server.tcp_connection = server_json["tcp_connection"].get<bool>();
                    }
                }

                if (const auto error = params.optimization.validate(); !error.empty()) {
                    return std::unexpected(config_import_error("Invalid optimization parameters: " + error, path));
                }
                if (const auto error = params.dataset.validate(); !error.empty()) {
                    return std::unexpected(config_import_error("Invalid dataset parameters: " + error, path));
                }
                return params;
            } catch (const std::exception& e) {
                return std::unexpected(config_import_error(std::format("Error parsing training parameters: {}", e.what()), path));
            }
        }

        std::expected<void, std::string> save_training_parameters_to_json(
            const TrainingParameters& params,
            const std::filesystem::path& output_path) {
            try {
                auto opt_copy = params.optimization;
                opt_copy.remove_step_scaling();

                nlohmann::json json;
                json["dataset"] = params.dataset.to_json();
                json["server"] = params.server.to_json();
                json["optimization"] = opt_copy.to_json();
                if (params.cropbox)
                    json["cropbox"] = *params.cropbox;
                if (params.cropbox_rotation)
                    json["cropbox_rotation"] = *params.cropbox_rotation;

                const auto now = std::chrono::system_clock::now();
                const auto time_t_val = std::chrono::system_clock::to_time_t(now);
                std::tm tm{};
#ifdef _WIN32
                localtime_s(&tm, &time_t_val);
#else
                localtime_r(&time_t_val, &tm);
#endif
                std::stringstream ss;
                ss << std::put_time(&tm, "%Y-%m-%d %H:%M:%S");
                json["timestamp"] = ss.str();

                const std::filesystem::path filepath = (output_path.extension() == ".json")
                                                           ? output_path
                                                           : output_path / "training_config.json";
                std::ofstream file;
                if (!open_file_for_write(filepath, file)) {
                    return std::unexpected(std::format("Cannot write: {}", path_to_utf8(filepath)));
                }

                file << json.dump(4);
                LOG_INFO("Saved config: {}", path_to_utf8(filepath));
                return {};
            } catch (const std::exception& e) {
                return std::unexpected(std::format("Error saving training parameters: {}", e.what()));
            }
        }

        namespace {
            InputLutCheck& input_lut_check() {
                static InputLutCheck check;
                return check;
            }
        } // namespace

        void set_input_lut_check(InputLutCheck check) {
            input_lut_check() = std::move(check);
        }

        std::optional<std::string> check_input_lut(const std::string& spec) {
            const auto& check = input_lut_check();
            return check && !spec.empty() ? check(spec) : std::nullopt;
        }

        LoadingParams LoadingParams::from_json(const nlohmann::json& j) {

            LoadingParams params;
            if (j.contains("use_cpu_memory")) {
                params.use_cpu_memory = j["use_cpu_memory"];
            }
            if (j.contains("min_cpu_free_memory_ratio")) {
                params.min_cpu_free_memory_ratio = j["min_cpu_free_memory_ratio"];
            }
            if (j.contains("min_cpu_free_GB")) {
                params.min_cpu_free_GB = j["min_cpu_free_GB"];
            }
            if (j.contains("print_cache_status")) {
                params.print_cache_status = j["print_cache_status"];
            }
            if (j.contains("print_status_freq_num")) {
                params.print_status_freq_num = j["print_status_freq_num"];
            }
            if (j.contains("use_16bit_color")) {
                params.use_16bit_color = j["use_16bit_color"];
            } else if (j.contains("use_8bit_color")) {
                params.use_16bit_color = !j["use_8bit_color"].get<bool>();
            }
            if (j.contains("sharpen_kernel")) {
                const auto name = j["sharpen_kernel"].get<std::string>();
                if (const auto kernel = sharpen_kernel_from_string(name))
                    params.sharpen.kernel = *kernel;
                else
                    LOG_WARN("Unknown sharpen kernel '{}' in loading parameters; using usm", name);
            }
            if (j.contains("sharpen_amount"))
                params.sharpen.amount = j["sharpen_amount"].get<float>();
            if (j.contains("sharpen_radius"))
                params.sharpen.radius = j["sharpen_radius"].get<float>();
            if (j.contains("sharpen_threshold"))
                params.sharpen.threshold = j["sharpen_threshold"].get<float>();
            if (j.contains("input_lut"))
                params.input_lut = j["input_lut"].get<std::string>();

            return params;
        }

        nlohmann::json LoadingParams::to_json() const {
            nlohmann::json loading_json;
            loading_json["use_cpu_memory"] = use_cpu_memory;
            loading_json["min_cpu_free_memory_ratio"] = min_cpu_free_memory_ratio;
            loading_json["min_cpu_free_GB"] = min_cpu_free_GB;
            loading_json["print_cache_status"] = print_cache_status;
            loading_json["print_status_freq_num"] = print_status_freq_num;
            loading_json["use_16bit_color"] = use_16bit_color;
            loading_json["sharpen_kernel"] = std::string(sharpen_kernel_name(sharpen.kernel));
            loading_json["sharpen_amount"] = sharpen.amount;
            loading_json["sharpen_radius"] = sharpen.radius;
            loading_json["sharpen_threshold"] = sharpen.threshold;
            loading_json["input_lut"] = input_lut;

            return loading_json;
        }

        nlohmann::json ServerConfig::to_json() const {
            nlohmann::json json;
            json["tcp_server_connection_port"] = tcp_server_connection_port;
            json["tcp_broadcast_connection_port"] = tcp_broadcast_connection_port;
            json["tcp_connection"] = tcp_connection;

            return json;
        }

        ServerConfig ServerConfig::from_json(const nlohmann::json& j) {
            ServerConfig server;

            if (j.contains("tcp_server_connection_port")) {
                server.tcp_server_connection_port = j["tcp_server_connection_port"].get<int>();
            }
            if (j.contains("tcp_broadcast_connection_port")) {
                server.tcp_broadcast_connection_port = j["tcp_broadcast_connection_port"].get<int>();
            }
            if (j.contains("tcp_connection")) {
                server.tcp_connection = j["tcp_connection"].get<bool>();
            }

            return server;
        }

        nlohmann::json DatasetConfig::to_json() const {
            nlohmann::json json;

            json["data_path"] = path_to_utf8(data_path);
            json["output_folder"] = path_to_utf8(output_path);
            json["images"] = images;
            json["resize_factor"] = resize_factor;
            json["test_every"] = test_every;
            json["timelapse_images"] = timelapse_images;
            json["timelapse_every"] = timelapse_every;
            json["max_width"] = max_width;
            json["min_track_length"] = min_track_length;
            json["dataloader_seed"] = dataloader_seed;
            if (colmap_from_scene)
                json["colmap_from_scene"] = true;
            json["loading_params"] = loading_params.to_json();
            json["invert_masks"] = invert_masks;
            json["mask_threshold"] = mask_threshold;
            json["centralize_dataset"] = centralize_dataset;
            if (!output_name.empty())
                json["output_name"] = output_name;
            if (!camera_masks.empty()) {
                auto arr = nlohmann::json::array();
                for (const auto& cm : camera_masks) {
                    arr.push_back(nlohmann::json{
                        {"camera", cm.camera},
                        {"file", path_to_utf8(cm.file)},
                    });
                }
                json["camera_masks"] = std::move(arr);
            }

            return json;
        }

        DatasetConfig DatasetConfig::from_json(const nlohmann::json& j) {
            DatasetConfig dataset;

            // Use utf8_to_path for proper Unicode handling since JSON is UTF-8 encoded
            dataset.data_path = utf8_to_path(j.at("data_path").get<std::string>());
            dataset.images = j.at("images").get<std::string>();
            dataset.resize_factor = j.at("resize_factor").get<int>();
            dataset.max_width = j.at("max_width").get<int>();
            if (j.contains("min_track_length")) {
                dataset.min_track_length = j["min_track_length"].get<int>();
            }
            if (j.contains("dataloader_seed")) {
                dataset.dataloader_seed = j["dataloader_seed"].get<int>();
            }
            dataset.colmap_from_scene = j.value("colmap_from_scene", false);
            dataset.test_every = j.at("test_every").get<int>();
            if (j.contains("timelapse_images")) {
                dataset.timelapse_images =
                    j["timelapse_images"]
                        .get<std::vector<std::string>>();
            }
            if (j.contains("timelapse_every")) {
                dataset.timelapse_every =
                    j["timelapse_every"].get<int>();
            }
            dataset.output_path = utf8_to_path(j.at("output_folder").get<std::string>());

            if (j.contains("output_name")) {
                dataset.output_name = j["output_name"].get<std::string>();
            }
            if (j.contains("loading_params")) {
                dataset.loading_params = LoadingParams::from_json(j["loading_params"]);
            }
            if (j.contains("invert_masks")) {
                dataset.invert_masks = j["invert_masks"].get<bool>();
            }
            if (j.contains("mask_threshold")) {
                dataset.mask_threshold = j["mask_threshold"].get<float>();
            }
            if (j.contains("centralize_dataset")) {
                dataset.centralize_dataset = j["centralize_dataset"].get<std::string>();
            }
            if (j.contains("camera_masks") && j["camera_masks"].is_array()) {
                dataset.camera_masks.clear();
                for (const auto& entry : j["camera_masks"]) {
                    if (entry.is_object() && entry.contains("file") && entry["file"].is_string()) {
                        dataset.camera_masks.push_back(CameraMaskSpec{
                            .camera = entry.value("camera", std::string{}),
                            .file = utf8_to_path(entry["file"].get<std::string>()),
                        });
                    } else if (entry.is_string()) {
                        if (auto parsed = parse_camera_mask_spec(entry.get<std::string>()))
                            dataset.camera_masks.push_back(std::move(*parsed));
                    }
                }
            }

            return dataset;
        }

        std::expected<BatchTrainingParameters, lfs::Error> read_batch_training_parameters_from_json(
            const std::filesystem::path& path,
            const BatchTrainingParameters& defaults) {
            auto json_result = read_config_json(path);
            if (!json_result) {
                return std::unexpected(std::move(json_result.error()));
            }

            const auto& j = *json_result;
            BatchTrainingParameters params = defaults;
            params.config_file = path;

            const auto fail = [&](std::string detail) {
                return std::unexpected(config_import_error(std::move(detail), path));
            };
            // Training options only come through "args", parsed like the command line.
            const auto read_args = [](const nlohmann::json& value, std::vector<std::string>& out) {
                if (!value.is_array())
                    return false;
                for (const auto& arg : value) {
                    if (!arg.is_string())
                        return false;
                    out.push_back(arg.get<std::string>());
                }
                return true;
            };
            const auto near_manifest = [&](const nlohmann::json& value) {
                auto resolved = utf8_to_path(value.get<std::string>());
                if (resolved.is_relative())
                    return (lfs::core::native_fs::current_path() / path.parent_path() / resolved).lexically_normal();
                return resolved;
            };

            const auto parse_job_item = [&](const nlohmann::json& job_json) -> std::expected<BatchJobItem, lfs::Error> {
                if (!job_json.is_object())
                    return fail("Batch job entry must be a JSON object");
                static constexpr std::string_view job_keys[] = {"dataset", "name", "output", "config", "args"};
                BatchJobItem item;
                for (const auto& [key, value] : job_json.items()) {
                    if (std::ranges::find(job_keys, key) == std::end(job_keys))
                        return fail(std::format("Unknown batch job key \"{}\". Pass training options in \"args\"", key));
                    if (key == "args" ? !read_args(value, item.extra_args) : !value.is_string())
                        return fail(std::format("Batch job \"{}\" has the wrong type", key));
                }
                if (!job_json.contains("dataset"))
                    return fail("Batch job is missing \"dataset\"");
                if (job_json["dataset"].get<std::string>().empty())
                    return fail("Batch job dataset must not be empty");
                item.dataset_path = near_manifest(job_json["dataset"]);
                if (job_json.contains("name"))
                    item.name = job_json["name"].get<std::string>();
                if (job_json.contains("output"))
                    item.output_path = near_manifest(job_json["output"]);
                if (job_json.contains("config"))
                    item.config_file = near_manifest(job_json["config"]);
                return item;
            };
            const auto read_jobs = [&](const nlohmann::json& jobs) -> std::expected<void, lfs::Error> {
                for (const auto& item_json : jobs) {
                    auto job = parse_job_item(item_json);
                    if (!job)
                        return std::unexpected(job.error());
                    params.jobs.push_back(std::move(*job));
                }
                return {};
            };

            if (j.is_array()) {
                if (auto read = read_jobs(j); !read)
                    return std::unexpected(read.error());
                return params;
            }
            if (!j.is_object())
                return fail("Batch configuration must be a JSON object or array");

            static constexpr std::string_view keys[] = {"args", "jobs", "output_dir", "summary_file", "report_file",
                                                        "continue_on_failure", "recursive", "dry_run", "timeout_minutes"};
            for (const auto& [key, value] : j.items()) {
                if (std::ranges::find(keys, key) == std::end(keys))
                    return fail(std::format("Unknown batch configuration key \"{}\". Pass training options in \"args\"", key));
                const bool valid = key == "args"              ? read_args(value, params.shared_args)
                                   : key == "jobs"            ? value.is_array()
                                   : key == "timeout_minutes" ? value.is_number_integer() && value.get<int64_t>() >= 0 &&
                                                                    value.get<int64_t>() <= std::numeric_limits<int>::max()
                                   : key.ends_with("_dir") || key.ends_with("_file") ? value.is_string()
                                                                                     : value.is_boolean();
                if (!valid)
                    return fail(std::format("Batch configuration \"{}\" has the wrong type", key));
            }
            if (j.contains("output_dir"))
                params.output_dir = near_manifest(j["output_dir"]);
            if (j.contains("continue_on_failure"))
                params.continue_on_failure = j["continue_on_failure"].get<bool>();
            if (j.contains("recursive"))
                params.recursive = j["recursive"].get<bool>();
            if (j.contains("dry_run"))
                params.dry_run = j["dry_run"].get<bool>();
            if (j.contains("timeout_minutes"))
                params.timeout_minutes = static_cast<int>(j["timeout_minutes"].get<int64_t>());
            if (j.contains("summary_file"))
                params.summary_file = near_manifest(j["summary_file"]);
            if (j.contains("report_file"))
                params.report_file = near_manifest(j["report_file"]);
            if (j.contains("jobs")) {
                if (auto read = read_jobs(j["jobs"]); !read)
                    return std::unexpected(read.error());
            }
            return params;
        }

    } // namespace param
} // namespace lfs::core
