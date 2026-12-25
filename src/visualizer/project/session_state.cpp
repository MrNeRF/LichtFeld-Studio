/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "project/session_state.hpp"
#include "core/native_fs.hpp"
#include "operator/ops/model_alignment_ops.hpp"

#include "core/error.hpp"
#include "core/error_bus.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/scene.hpp"
#include "gui/editor/python_editor.hpp"
#include "gui/error_event_bridge.hpp"
#include "gui/gui_input.hpp"
#include "gui/gui_manager.hpp"
#include "gui/panel_registry.hpp"
#include "gui/panels/python_console_panel.hpp"
#include "gui/panels/windows_console_utils.hpp"
#include "gui/scene_tree_session.hpp"
#include "gui/ui_context.hpp"
#include "input/input_controller.hpp"
#include "io/capture_omit_filter.hpp"
#include "io/video/video_export_options.hpp"
#include "rendering/render_constants.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/viewport_request_builder.hpp"
#include "scene/scene_manager.hpp"
#include "screen/screen.hpp"
#include "screen/view3d_space.hpp"
#include "sequencer/sequencer_controller.hpp"
#include "shaders/shader_api.hpp"
#include "tools/selection_tool.hpp"
#include "tools/unified_tool_registry.hpp"
#include "visualizer/nodes/modifier_manager.hpp"
#include "visualizer_impl.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <glm/gtc/quaternion.hpp>
#include <nlohmann/json.hpp>

namespace lfs::vis::project {

    namespace {

        using Json = SessionJson;

        bool is_builtin_environment(const std::string_view path) {
            return path == lfs::vis::kDefaultEnvironmentMapPath ||
                   path == "environments/alps_field_1k.hdr";
        }

        lfs::Error session_state_error(
            const lfs::ErrorCode code,
            std::string detail,
            const std::string_view field) {
            lfs::SmallFields fields;
            fields.add("field", field);
            return lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::IO,
                .severity = lfs::Severity::Error,
                .retryability =
                    lfs::Retryability::NotRetryable,
                .operation_id = {},
                .user_message =
                    "The project GUI session cannot be restored.",
                .detail = std::move(detail),
                .detection = LFS_SOURCE_SITE_CURRENT(),
                .fields = std::move(fields),
                .native = std::nullopt,
            });
        }

        template <typename T>
        lfs::Result<T> fail(
            const lfs::ErrorCode code,
            std::string detail,
            const std::string_view field) {
            if constexpr (std::same_as<T, void>) {
                return lfs::Status::failure(
                    session_state_error(
                        code, std::move(detail), field));
            } else {
                return session_state_error(
                    code, std::move(detail), field);
            }
        }

        lfs::Result<Json> chapter_root(
            const lfs::io::JsonChapterDom& dom,
            const std::string_view chapter) {
            try {
                auto root = Json::parse(dom.dump());
                if (!root.is_object()) {
                    return fail<Json>(
                        lfs::ErrorCode::DataLoss,
                        "Session chapter root is not an object",
                        chapter);
                }
                return root;
            } catch (
                const nlohmann::json::exception& error) {
                return fail<Json>(
                    lfs::ErrorCode::DataLoss,
                    error.what(), chapter);
            }
        }

        template <typename T>
        std::optional<T> scalar(
            const Json& object,
            const std::string_view key) {
            if (!object.is_object())
                return std::nullopt;
            const auto found =
                object.find(std::string(key));
            if (found == object.end())
                return std::nullopt;
            try {
                if constexpr (std::same_as<T, bool>) {
                    if (!found->is_boolean())
                        return std::nullopt;
                } else if constexpr (
                    std::same_as<T, std::string>) {
                    if (!found->is_string())
                        return std::nullopt;
                } else if constexpr (
                    std::integral<T>) {
                    if (!found->is_number_integer() &&
                        !found->is_number_unsigned())
                        return std::nullopt;
                } else if constexpr (
                    std::floating_point<T>) {
                    if (!found->is_number())
                        return std::nullopt;
                }
                const T value = found->get<T>();
                if constexpr (std::floating_point<T>) {
                    if (!std::isfinite(value))
                        return std::nullopt;
                }
                return value;
            } catch (
                const nlohmann::json::exception&) {
                return std::nullopt;
            }
        }

        template <typename T>
        lfs::Result<void> assign_required(
            const Json& object,
            const std::string_view key,
            T& destination,
            const std::string_view prefix =
                "VIEW.render_settings") {
            const auto value = scalar<T>(object, key);
            if (!value) {
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "Required session field is missing or has the wrong type",
                    std::string(prefix) + "." +
                        std::string(key));
            }
            destination = *value;
            return {};
        }

        template <std::size_t Size>
        std::optional<std::array<float, Size>>
        number_array(const Json& value) {
            if (!value.is_array() ||
                value.size() != Size)
                return std::nullopt;
            std::array<float, Size> result{};
            for (std::size_t index = 0;
                 index < Size; ++index) {
                if (!value[index].is_number())
                    return std::nullopt;
                try {
                    result[index] =
                        value[index].get<float>();
                } catch (
                    const nlohmann::json::exception&) {
                    return std::nullopt;
                }
                if (!std::isfinite(result[index]))
                    return std::nullopt;
            }
            return result;
        }

        template <std::size_t Size>
        Json json_array(
            const std::array<float, Size>& values) {
            Json result = Json::array();
            for (const float value : values)
                result.push_back(value);
            return result;
        }

        Json vec3_json(const glm::vec3& value) {
            return Json::array(
                {value.x, value.y, value.z});
        }

        lfs::Result<glm::vec3> required_vec3(
            const Json& object,
            const std::string_view key,
            const std::string_view prefix =
                "VIEW.render_settings") {
            if (!object.is_object()) {
                return fail<glm::vec3>(
                    lfs::ErrorCode::DataLoss,
                    "Expected an object", prefix);
            }
            const auto found =
                object.find(std::string(key));
            if (found == object.end()) {
                return fail<glm::vec3>(
                    lfs::ErrorCode::DataLoss,
                    "Required vector is missing",
                    std::string(prefix) + "." +
                        std::string(key));
            }
            const auto values = number_array<3>(*found);
            if (!values) {
                return fail<glm::vec3>(
                    lfs::ErrorCode::DataLoss,
                    "Required vector must contain three finite numbers",
                    std::string(prefix) + "." +
                        std::string(key));
            }
            return glm::vec3{
                (*values)[0], (*values)[1], (*values)[2]};
        }

        std::array<float, 9> matrix_array(
            const glm::mat3& value) {
            std::array<float, 9> result{};
            std::size_t index = 0;
            for (int column = 0;
                 column < 3; ++column) {
                for (int row = 0;
                     row < 3; ++row) {
                    result[index++] =
                        value[column][row];
                }
            }
            return result;
        }

        glm::mat3 array_matrix(
            const std::array<float, 9>& value) {
            glm::mat3 result{1.0f};
            std::size_t index = 0;
            for (int column = 0;
                 column < 3; ++column) {
                for (int row = 0;
                     row < 3; ++row) {
                    result[column][row] =
                        value[index++];
                }
            }
            return result;
        }

        std::array<float, 3> vector_array(
            const glm::vec3& value) {
            return {value.x, value.y, value.z};
        }

        glm::vec3 array_vector(
            const std::array<float, 3>& value) {
            return {value[0], value[1], value[2]};
        }

        template <typename T>
        bool assign_optional(
            const Json& object,
            const std::string_view key,
            T& destination) {
            if (const auto value =
                    scalar<T>(object, key)) {
                destination = *value;
                return true;
            }
            return false;
        }

        template <typename Owner>
        struct JsonField {
            using Writer = std::function<Json(const Owner&)>;
            using Reader = std::function<lfs::Result<void>(
                const Json&,
                Owner&,
                std::string_view,
                std::string_view)>;

            JsonField(const std::string_view field_name, Writer writer, Reader reader)
                : name(field_name),
                  write(std::move(writer)),
                  read(std::move(reader)) {}

            // A field of a base struct, e.g. ViewSettings, is a field of the
            // derived RenderSettings too.
            template <typename Base>
                requires(!std::same_as<Base, Owner> && std::derived_from<Owner, Base>)
            JsonField(JsonField<Base> base)
                : name(base.name),
                  write([w = std::move(base.write)](const Owner& source) { return w(source); }),
                  read([r = std::move(base.read)](const Json& json, Owner& destination,
                                                  const std::string_view prefix,
                                                  const std::string_view field) {
                      return r(json, destination, prefix, field);
                  }) {}

            std::string_view name;
            Writer write;
            Reader read;
        };

        template <typename Owner, typename Member>
        JsonField<Owner> required_field(
            const std::string_view name,
            Member Owner::*member) {
            return JsonField<Owner>(
                name,
                [member](const Owner& source) { return Json(source.*member); },
                [member](
                    const Json& json,
                    Owner& destination,
                    const std::string_view prefix,
                    const std::string_view field) { return assign_required(
                                                        json,
                                                        field,
                                                        destination.*member,
                                                        prefix); });
        }

        template <typename Owner, typename Member>
        JsonField<Owner> optional_field(
            const std::string_view name,
            Member Owner::*member) {
            return JsonField<Owner>(
                name,
                [member](const Owner& source) { return Json(source.*member); },
                [member](
                    const Json& json,
                    Owner& destination,
                    std::string_view,
                    const std::string_view field) {
                    (void)assign_optional(
                        json, field, destination.*member);
                    return lfs::Result<void>{}; });
        }

        // Written for earlier readers, which require the key; ignored when reading.
        template <typename Owner>
        JsonField<Owner> legacy_vec3_field(
            const std::string_view name,
            const glm::vec3 value) {
            return JsonField<Owner>(
                name,
                [value](const Owner&) { return vec3_json(value); },
                [](const Json&, Owner&, std::string_view, std::string_view) { return lfs::Result<void>{}; });
        }

        template <typename Owner>
        JsonField<Owner> optional_vec3_field(
            const std::string_view name,
            glm::vec3 Owner::*member) {
            return JsonField<Owner>(
                name,
                [member](const Owner& source) { return vec3_json(source.*member); },
                [member](
                    const Json& json,
                    Owner& destination,
                    const std::string_view prefix,
                    const std::string_view field) {
                    if (!json.contains(field))
                        return lfs::Result<void>{};
                    auto value = required_vec3(
                        json, field, prefix);
                    if (!value) {
                        return lfs::Status::failure(
                            std::move(value).error());
                    }
                    destination.*member = *value;
                    return lfs::Result<void>{}; });
        }

        template <typename Owner>
        JsonField<Owner> vec3_field(
            const std::string_view name,
            glm::vec3 Owner::*member) {
            return JsonField<Owner>(
                name,
                [member](const Owner& source) { return vec3_json(source.*member); },
                [member](
                    const Json& json,
                    Owner& destination,
                    const std::string_view prefix,
                    const std::string_view field) {
                    auto value = required_vec3(
                        json, field, prefix);
                    if (!value) {
                        return lfs::Status::failure(
                            std::move(value).error());
                    }
                    destination.*member = *value;
                    return lfs::Result<void>{}; });
        }

        template <typename Owner, typename Enum,
                  typename AfterAssign = std::nullptr_t>
        JsonField<Owner> enum_field(
            const std::string_view name,
            Enum Owner::*member,
            const int minimum,
            const int maximum,
            AfterAssign after_assign = nullptr) {
            return JsonField<Owner>(
                name,
                [member](const Owner& source) { return Json(static_cast<int>(source.*member)); },
                [=](
                    const Json& json,
                    Owner& destination,
                    const std::string_view prefix,
                    const std::string_view field) {
                    int value = 0;
                    if (auto status = assign_required(
                            json, field, value, prefix);
                        !status) {
                        return status;
                    }
                    if (value < minimum || value > maximum) {
                        destination.*member = Owner{}.*member;
                    } else {
                        destination.*member = static_cast<Enum>(value);
                    }
                    if constexpr (!std::same_as<
                                      AfterAssign,
                                      std::nullptr_t>)
                        after_assign(destination);
                    return lfs::Result<void>{}; });
        }

        template <typename Owner, typename Writer, typename Reader>
        JsonField<Owner> custom_field(
            const std::string_view name,
            Writer write,
            Reader read) {
            return JsonField<Owner>(name, std::move(write), std::move(read));
        }

        // Present-but-invalid values still fail the read; missing keys keep the
        // destination unchanged. Used for VIEW fields that moved onto the screen.
        template <typename Owner>
        JsonField<Owner> skip_if_missing(JsonField<Owner> field) {
            auto read = std::move(field.read);
            field.read = [read](const Json& json, Owner& destination,
                                const std::string_view prefix,
                                const std::string_view name) {
                if (!json.contains(std::string(name)))
                    return lfs::Result<void>{};
                return read(json, destination, prefix, name);
            };
            return field;
        }

        template <typename Owner>
        Json fields_to_json(
            const Owner& source,
            const std::vector<JsonField<Owner>>& fields) {
            Json result = Json::object();
            for (const auto& field : fields) {
                result[std::string(field.name)] =
                    field.write(source);
            }
            return result;
        }

        template <typename Owner>
        void append_fields(
            Json& result,
            const Owner& source,
            const std::vector<JsonField<Owner>>& fields) {
            for (const auto& field : fields) {
                result[std::string(field.name)] =
                    field.write(source);
            }
        }

        template <typename Owner>
        lfs::Result<void> read_fields(
            const Json& json,
            Owner& destination,
            const std::string_view prefix,
            const std::vector<JsonField<Owner>>& fields) {
            for (const auto& field : fields) {
                if (auto status = field.read(
                        json,
                        destination,
                        prefix,
                        field.name);
                    !status) {
                    return status;
                }
            }
            return {};
        }

        template <typename Owner, std::size_t Size>
        JsonField<Owner> array_field(
            const std::string_view name,
            std::array<float, Size> Owner::*member) {
            return custom_field<Owner>(
                name,
                [member](const Owner& source) {
                    return json_array(source.*member);
                },
                [member](const Json& json,
                         Owner& destination,
                         const std::string_view prefix,
                         const std::string_view field) {
                    const auto found =
                        json.find(std::string(field));
                    if (found == json.end()) {
                        return fail<void>(
                            lfs::ErrorCode::DataLoss,
                            "Panel camera field is missing",
                            std::string(prefix) + "." +
                                std::string(field));
                    }
                    const auto values =
                        number_array<Size>(*found);
                    if (!values) {
                        return fail<void>(
                            lfs::ErrorCode::DataLoss,
                            "Panel camera field must contain finite numbers",
                            std::string(prefix) + "." +
                                std::string(field));
                    }
                    destination.*member = *values;
                    return lfs::Result<void>{};
                });
        }

        template <typename Owner>
        JsonField<Owner> nullable_positive_float_field(
            const std::string_view name,
            std::optional<float> Owner::*member) {
            return custom_field<Owner>(
                name,
                [member](const Owner& source) {
                    const auto& value = source.*member;
                    return value ? Json(*value) : Json(nullptr);
                },
                [member](const Json& json,
                         Owner& destination,
                         const std::string_view prefix,
                         const std::string_view field) {
                    const auto found =
                        json.find(std::string(field));
                    if (found == json.end()) {
                        return fail<void>(
                            lfs::ErrorCode::DataLoss,
                            "Panel camera ortho_scale is missing",
                            std::string(prefix) + "." +
                                std::string(field));
                    }
                    if (found->is_null()) {
                        (destination.*member).reset();
                        return lfs::Result<void>{};
                    }
                    if (!found->is_number()) {
                        return fail<void>(
                            lfs::ErrorCode::DataLoss,
                            "Panel camera ortho scale must be a number or null",
                            std::string(prefix) + "." +
                                std::string(field));
                    }
                    const auto value =
                        scalar<float>(json, field);
                    if (!value || *value <= 0.0f) {
                        return fail<void>(
                            lfs::ErrorCode::DataLoss,
                            "Panel camera ortho scale must be positive and finite",
                            std::string(prefix) + "." +
                                std::string(field));
                    }
                    destination.*member = *value;
                    return lfs::Result<void>{};
                });
        }

        Json::const_iterator find_required_object(
            const Json& parent,
            const std::string_view key) {
            if (!parent.is_object())
                return parent.end();
            const auto found =
                parent.find(std::string(key));
            if (found == parent.end() ||
                !found->is_object())
                return parent.end();
            return found;
        }

        Json::const_iterator find_required_array(
            const Json& parent,
            const std::string_view key) {
            if (!parent.is_object())
                return parent.end();
            const auto found =
                parent.find(std::string(key));
            if (found == parent.end() ||
                !found->is_array())
                return parent.end();
            return found;
        }

        const auto& ppisp_override_fields() {
            using Overrides = std::remove_cvref_t<
                decltype(std::declval<RenderSettings>()
                             .ppisp_overrides)>;
            static const std::vector<JsonField<Overrides>> fields{
                required_field("exposure_offset", &Overrides::exposure_offset),
                required_field("vignette_enabled", &Overrides::vignette_enabled),
                required_field("vignette_strength", &Overrides::vignette_strength),
                required_field("wb_temperature", &Overrides::wb_temperature),
                required_field("wb_tint", &Overrides::wb_tint),
                required_field("color_red_x", &Overrides::color_red_x),
                required_field("color_red_y", &Overrides::color_red_y),
                required_field("color_green_x", &Overrides::color_green_x),
                required_field("color_green_y", &Overrides::color_green_y),
                required_field("color_blue_x", &Overrides::color_blue_x),
                required_field("color_blue_y", &Overrides::color_blue_y),
                required_field("gamma_multiplier", &Overrides::gamma_multiplier),
                required_field("gamma_red", &Overrides::gamma_red),
                required_field("gamma_green", &Overrides::gamma_green),
                required_field("gamma_blue", &Overrides::gamma_blue),
                required_field("crf_toe", &Overrides::crf_toe),
                required_field("crf_shoulder", &Overrides::crf_shoulder),
            };
            return fields;
        }

        const auto& render_settings_fields() {
            static const std::vector<JsonField<RenderSettings>> fields{
                skip_if_missing(required_field("focal_length_mm", &RenderSettings::focal_length_mm)),
                optional_field("haze_enabled", &RenderSettings::haze_enabled),
                optional_field("haze_mode", &RenderSettings::haze_mode),
                optional_field("haze_strength", &RenderSettings::haze_strength),
                optional_field("haze_visibility", &RenderSettings::haze_visibility),
                optional_field("haze_start", &RenderSettings::haze_start),
                optional_field("haze_variation", &RenderSettings::haze_variation),
                optional_field("haze_scale", &RenderSettings::haze_scale),
                optional_field("haze_turbulence", &RenderSettings::haze_turbulence),
                optional_field("haze_direction", &RenderSettings::haze_direction),
                optional_field("haze_speed", &RenderSettings::haze_speed),
                optional_field("haze_offset_x", &RenderSettings::haze_offset_x),
                optional_field("haze_offset_z", &RenderSettings::haze_offset_z),
                optional_vec3_field("haze_color", &RenderSettings::haze_color),
                optional_field("chromatic_aberration_enabled", &RenderSettings::chromatic_aberration_enabled),
                optional_field("chromatic_shift", &RenderSettings::chromatic_shift),
                optional_field("chromatic_edge_bias", &RenderSettings::chromatic_edge_bias),
                optional_field("chromatic_reverse", &RenderSettings::chromatic_reverse),
                optional_field("depth_of_field", &RenderSettings::depth_of_field),
                optional_field("focus_distance", &RenderSettings::focus_distance),
                optional_field("aperture_fstop", &RenderSettings::aperture_fstop),
                optional_field("lens_scene_units_per_meter", &RenderSettings::lens_scene_units_per_meter),
                optional_field("focus_point_locked", &RenderSettings::focus_point_locked),
                optional_field("show_focus_point", &RenderSettings::show_focus_point),
                optional_vec3_field("focus_point", &RenderSettings::focus_point),
                required_field("scaling_modifier", &RenderSettings::scaling_modifier),
                required_field("antialiasing", &RenderSettings::antialiasing),
                required_field("mip_filter", &RenderSettings::mip_filter),
                required_field("sh_degree", &RenderSettings::sh_degree),
                required_field("render_scale", &RenderSettings::render_scale),
                enum_field("camera_metrics_mode", &RenderSettings::camera_metrics_mode,
                           0, 2),
                required_field("show_crop_box", &RenderSettings::show_crop_box),
                required_field("use_crop_box", &RenderSettings::use_crop_box),
                required_field("show_ellipsoid", &RenderSettings::show_ellipsoid),
                required_field("use_ellipsoid", &RenderSettings::use_ellipsoid),
                optional_field("selection_outline", &RenderSettings::selection_outline),
                optional_field("selection_outline_opacity", &RenderSettings::selection_outline_opacity),
                optional_field("selection_outline_width", &RenderSettings::selection_outline_width),
                optional_field("selection_outline_threshold", &RenderSettings::selection_outline_threshold),
                optional_field("selection_outline_holes", &RenderSettings::selection_outline_holes),
                optional_vec3_field("selection_outline_color", &RenderSettings::selection_outline_color),
                required_field("desaturate_unselected", &RenderSettings::desaturate_unselected),
                required_field("desaturate_cropping", &RenderSettings::desaturate_cropping),
                skip_if_missing(custom_field<RenderSettings>(
                    "hide_outside_depth_box",
                    [](const RenderSettings& settings) {
                        return Json(settings.depth_filter_viz_mode == 2);
                    },
                    [](const Json& json, RenderSettings& settings,
                       std::string_view prefix, std::string_view field) {
                        if (json.contains("depth_filter_viz_mode")) {
                            return lfs::Result<void>{};
                        }
                        bool value = false;
                        if (auto status = assign_required(json, field, value, prefix); !status) {
                            return status;
                        }
                        settings.depth_filter_viz_mode = value ? 2 : 0;
                        return lfs::Result<void>{};
                    })),
                skip_if_missing(custom_field<RenderSettings>(
                    "depth_filter_viz_mode",
                    [](const RenderSettings& settings) {
                        return Json(settings.depth_filter_viz_mode);
                    },
                    [](const Json& json, RenderSettings& settings,
                       std::string_view prefix, std::string_view field) {
                        if (!json.contains(field)) {
                            if (json.contains("hide_outside_depth_box")) {
                                return lfs::Result<void>{};
                            }
                            return fail<void>(
                                lfs::ErrorCode::DataLoss,
                                "VIEW depth-filter visualization mode is missing",
                                std::string(prefix) + "." + std::string(field));
                        }
                        int value = 0;
                        if (auto status = assign_required(json, field, value, prefix); !status) {
                            return status;
                        }
                        if (value < 0 || value > 2) {
                            return fail<void>(
                                lfs::ErrorCode::DataLoss,
                                "Unsupported depth-filter visualization mode",
                                std::string(prefix) + "." + std::string(field));
                        }
                        settings.depth_filter_viz_mode = value;
                        return lfs::Result<void>{};
                    })),
                required_field("crop_filter_for_selection", &RenderSettings::crop_filter_for_selection),
                required_field("apply_appearance_correction", &RenderSettings::apply_appearance_correction),
                enum_field("ppisp_mode", &RenderSettings::ppisp_mode,
                           0, 1),
                custom_field<RenderSettings>(
                    "ppisp_overrides",
                    [](const RenderSettings& settings) {
                        return fields_to_json(settings.ppisp_overrides,
                                              ppisp_override_fields());
                    },
                    [](const Json& json, RenderSettings& settings,
                       std::string_view prefix, std::string_view field) {
                        const auto found = find_required_object(json, field);
                        if (found == json.end()) {
                            return fail<void>(
                                lfs::ErrorCode::DataLoss,
                                "VIEW PPISP overrides are missing",
                                std::string(prefix) + "." + std::string(field));
                        }
                        return read_fields(
                            *found, settings.ppisp_overrides,
                            std::string(prefix) + "." + std::string(field),
                            ppisp_override_fields());
                    }),
                vec3_field("background_color", &RenderSettings::background_color),
                // Keep legacy environment_mode in [0, 1] so v0.5.4 readers accept projects with
                // an active skysphere; legacy nightlies that wrote 2 remain readable.
                custom_field<RenderSettings>(
                    "environment_mode",
                    [](const RenderSettings& settings) {
                        return Json(static_cast<int>(
                            settings.environment_mode == EnvironmentBackgroundMode::Equirectangular
                                ? EnvironmentBackgroundMode::Equirectangular
                                : EnvironmentBackgroundMode::SolidColor));
                    },
                    [](const Json& json, RenderSettings& settings,
                       std::string_view prefix, std::string_view field) {
                        int value = 0;
                        if (auto status = assign_required(json, field, value, prefix); !status)
                            return status;
                        if (value >= 0 && value <= 2) {
                            settings.environment_mode = static_cast<EnvironmentBackgroundMode>(value);
                        } else {
                            settings.environment_mode = RenderSettings{}.environment_mode;
                        }
                        return lfs::Result<void>{};
                    }),
                custom_field<RenderSettings>(
                    "environment_mode_skysphere",
                    [](const RenderSettings& settings) {
                        return Json(settings.environment_mode == EnvironmentBackgroundMode::Skysphere);
                    },
                    [](const Json& json, RenderSettings& settings,
                       std::string_view, std::string_view field) {
                        // Only upgrade when legacy environment_mode is explicitly 0 (SolidColor) so
                        // an older build switching to Equirectangular (1) or a future out-of-range
                        // mode while retaining this flag is never overridden on reopen.
                        if (scalar<bool>(json, field).value_or(false) &&
                            scalar<int>(json, "environment_mode").value_or(-1) == 0 &&
                            settings.environment_mode == EnvironmentBackgroundMode::SolidColor) {
                            settings.environment_mode = EnvironmentBackgroundMode::Skysphere;
                        }
                        return lfs::Result<void>{};
                    }),
                custom_field<RenderSettings>(
                    "environment_reference_uuid",
                    [](const RenderSettings&) { return Json(nullptr); },
                    [](const Json&, RenderSettings&, std::string_view,
                       std::string_view) { return lfs::Result<void>{}; }),
                custom_field<RenderSettings>(
                    "environment_builtin",
                    [](const RenderSettings& settings) {
                        return is_builtin_environment(settings.environment_map_path)
                                   ? Json(settings.environment_map_path)
                                   : Json(nullptr);
                    },
                    [](const Json& json, RenderSettings& settings,
                       std::string_view, std::string_view field) {
                        if (const auto value = scalar<std::string>(json, field))
                            settings.environment_map_path = *value;
                        return lfs::Result<void>{};
                    }),
                optional_field("color_exposure", &RenderSettings::color_exposure),
                optional_field("color_tonemapping", &RenderSettings::color_tonemapping),
                optional_field("splat_render_profile", &RenderSettings::splat_render_profile),
                optional_field("transparency_mode", &RenderSettings::transparency_mode),
                optional_field("stochastic_max_frames", &RenderSettings::stochastic_max_frames),
                required_field("environment_exposure", &RenderSettings::environment_exposure),
                required_field("environment_rotation_degrees", &RenderSettings::environment_rotation_degrees),
                skip_if_missing(required_field("show_coord_axes", &RenderSettings::show_coord_axes)),
                skip_if_missing(required_field("axes_size", &RenderSettings::axes_size)),
                skip_if_missing(custom_field<RenderSettings>(
                    "axes_visibility",
                    [](const RenderSettings& settings) {
                        return Json::array({settings.axes_visibility[0],
                                            settings.axes_visibility[1],
                                            settings.axes_visibility[2]});
                    },
                    [](const Json& json, RenderSettings& settings,
                       std::string_view prefix, std::string_view field) {
                        const auto found = find_required_array(json, field);
                        if (found == json.end() || found->size() != 3 ||
                            !std::ranges::all_of(*found, [](const Json& item) {
                                return item.is_boolean();
                            })) {
                            return fail<void>(
                                lfs::ErrorCode::DataLoss,
                                "Axes visibility must contain three booleans",
                                std::string(prefix) + "." + std::string(field));
                        }
                        for (std::size_t index = 0; index < 3; ++index)
                            settings.axes_visibility[index] = (*found)[index].get<bool>();
                        return lfs::Result<void>{};
                    })),
                skip_if_missing(required_field("show_grid", &RenderSettings::show_grid)),
                skip_if_missing(required_field("grid_plane", &RenderSettings::grid_plane)),
                skip_if_missing(required_field("grid_opacity", &RenderSettings::grid_opacity)),
                skip_if_missing(required_field("point_cloud_mode", &RenderSettings::point_cloud_mode)),
                skip_if_missing(required_field("voxel_size", &RenderSettings::voxel_size)),
                skip_if_missing(required_field("show_rings", &RenderSettings::show_rings)),
                skip_if_missing(required_field("ring_width", &RenderSettings::ring_width)),
                skip_if_missing(required_field("show_center_markers", &RenderSettings::show_center_markers)),
                skip_if_missing(required_field("show_camera_frustums", &RenderSettings::show_camera_frustums)),
                skip_if_missing(required_field("camera_frustum_scale", &RenderSettings::camera_frustum_scale)),
                optional_field("collision_preview_opacity", &RenderSettings::collision_preview_opacity),
                optional_field("hide_disabled_camera_frustums", &RenderSettings::hide_disabled_camera_frustums),
                vec3_field("train_camera_color", &RenderSettings::train_camera_color),
                vec3_field("eval_camera_color", &RenderSettings::eval_camera_color),
                skip_if_missing(required_field("show_pivot", &RenderSettings::show_pivot)),
                skip_if_missing(enum_field("split_view_mode", &RenderSettings::split_view_mode,
                                           0, 3)),
                skip_if_missing(enum_field("gt_comparison_mode", &RenderSettings::gt_comparison_mode,
                                           std::numeric_limits<int>::min(),
                                           std::numeric_limits<int>::max(),
                                           [](ViewSettings& settings) {
                                               sanitizeGTComparisonSettings(settings);
                                           })),
                skip_if_missing(required_field("split_position", &RenderSettings::split_position)),
                skip_if_missing(required_field("split_view_offset", &RenderSettings::split_view_offset)),
                custom_field<RenderSettings>(
                    "raster_backend",
                    [](const RenderSettings& settings) {
                        return Json(std::string(
                            lfs::rendering::gaussianRasterBackendId(
                                settings.raster_backend)));
                    },
                    [](const Json& json, RenderSettings& settings,
                       std::string_view prefix, std::string_view field) {
                        const auto value = scalar<std::string>(json, field);
                        if (!value) {
                            return fail<void>(
                                lfs::ErrorCode::DataLoss,
                                "Raster backend must be a string",
                                std::string(prefix) + "." + std::string(field));
                        }
                        settings.raster_backend =
                            lfs::rendering::isGaussianRasterBackendId(*value)
                                ? lfs::rendering::gaussianRasterBackendFromId(*value)
                                : RenderSettings{}.raster_backend;
                        settings.gut = lfs::rendering::isGutBackend(
                            settings.raster_backend);
                        return lfs::Result<void>{};
                    }),
                skip_if_missing(required_field("equirectangular", &RenderSettings::equirectangular)),
                skip_if_missing(required_field("orthographic", &RenderSettings::orthographic)),
                skip_if_missing(required_field("ortho_scale", &RenderSettings::ortho_scale)),
                optional_field("normal_view", &RenderSettings::normal_view),
                skip_if_missing(required_field("depth_view", &RenderSettings::depth_view)),
                skip_if_missing(required_field("depth_view_min", &RenderSettings::depth_view_min)),
                skip_if_missing(required_field("depth_view_max", &RenderSettings::depth_view_max)),
                skip_if_missing(enum_field("depth_visualization_mode", &RenderSettings::depth_visualization_mode,
                                           std::numeric_limits<int>::min(),
                                           std::numeric_limits<int>::max(),
                                           [](ViewSettings& settings) {
                                               sanitizeDepthViewSettings(settings);
                                           })),
                legacy_vec3_field<RenderSettings>("selection_color_committed", {0.859f, 0.325f, 0.325f}),
                vec3_field("selection_color_preview", &RenderSettings::selection_color_preview),
                vec3_field("selection_color_center_marker", &RenderSettings::selection_color_center_marker),
                required_field("depth_clip_enabled", &RenderSettings::depth_clip_enabled),
                required_field("depth_clip_far", &RenderSettings::depth_clip_far),
                required_field("mesh_wireframe", &RenderSettings::mesh_wireframe),
                vec3_field("mesh_wireframe_color", &RenderSettings::mesh_wireframe_color),
                required_field("mesh_wireframe_width", &RenderSettings::mesh_wireframe_width),
                vec3_field("mesh_light_dir", &RenderSettings::mesh_light_dir),
                required_field("mesh_light_intensity", &RenderSettings::mesh_light_intensity),
                required_field("mesh_ambient", &RenderSettings::mesh_ambient),
                required_field("mesh_backface_culling", &RenderSettings::mesh_backface_culling),
                required_field("mesh_shadow_enabled", &RenderSettings::mesh_shadow_enabled),
                required_field("mesh_shadow_resolution", &RenderSettings::mesh_shadow_resolution),
                skip_if_missing(required_field("depth_filter_enabled", &RenderSettings::depth_filter_enabled)),
                skip_if_missing(vec3_field("depth_filter_min", &RenderSettings::depth_filter_min)),
                skip_if_missing(vec3_field("depth_filter_max", &RenderSettings::depth_filter_max)),
                skip_if_missing(custom_field<RenderSettings>(
                    "depth_filter_transform",
                    [](const RenderSettings& settings) {
                        return Json{{"rotation", json_array(matrix_array(
                                                     glm::mat3_cast(settings.depth_filter_transform.getRotation())))},
                                    {"translation", vec3_json(
                                                        settings.depth_filter_transform.getTranslation())}};
                    },
                    [](const Json& json, RenderSettings& settings,
                       std::string_view prefix, std::string_view field) {
                        const auto transform = find_required_object(json, field);
                        if (transform == json.end()) {
                            return fail<void>(
                                lfs::ErrorCode::DataLoss,
                                "Depth-filter transform is missing",
                                std::string(prefix) + "." + std::string(field));
                        }
                        const auto rotation_it = transform->find("rotation");
                        const auto rotation = rotation_it == transform->end()
                                                  ? std::optional<std::array<float, 9>>{}
                                                  : number_array<9>(*rotation_it);
                        if (!rotation) {
                            return fail<void>(
                                lfs::ErrorCode::DataLoss,
                                "Depth-filter rotation must be a finite 3x3 matrix",
                                std::string(prefix) + "." + std::string(field) +
                                    ".rotation");
                        }
                        auto translation = required_vec3(
                            *transform, "translation",
                            std::string(prefix) + "." + std::string(field));
                        if (!translation)
                            return lfs::Status::failure(std::move(translation).error());
                        settings.depth_filter_transform =
                            lfs::geometry::EuclideanTransform(
                                glm::quat_cast(array_matrix(*rotation)), *translation);
                        return lfs::Result<void>{};
                    })),
                required_field("lod_enabled", &RenderSettings::lod_enabled),
                required_field("lod_auto_enable_rad", &RenderSettings::lod_auto_enable_rad),
                required_field("lod_max_splats", &RenderSettings::lod_max_splats),
                required_field("lod_render_scale", &RenderSettings::lod_render_scale),
                required_field("lod_behind_camera_penalty", &RenderSettings::lod_behind_camera_penalty),
                required_field("lod_cone_foveation", &RenderSettings::lod_cone_foveation),
                required_field("lod_cone_inner_degrees", &RenderSettings::lod_cone_inner_degrees),
                required_field("lod_cone_outer_degrees", &RenderSettings::lod_cone_outer_degrees),
                required_field("lod_page_pool_splats", &RenderSettings::lod_page_pool_splats),
                required_field("lod_pool_vram_fraction", &RenderSettings::lod_pool_vram_fraction),
                required_field("lod_fade_frames", &RenderSettings::lod_fade_frames),
                required_field("lod_debug_colors", &RenderSettings::lod_debug_colors),
            };
            return fields;
        }

        const auto& panel_camera_fields() {
            static const std::vector<
                JsonField<PanelCameraProjectState>>
                fields{
                    array_field("R", &PanelCameraProjectState::rotation),
                    array_field("t", &PanelCameraProjectState::translation),
                    array_field("pivot", &PanelCameraProjectState::pivot),
                    array_field("home_R", &PanelCameraProjectState::home_rotation),
                    array_field("home_t", &PanelCameraProjectState::home_translation),
                    array_field("home_pivot", &PanelCameraProjectState::home_pivot),
                    required_field("home_saved", &PanelCameraProjectState::home_saved),
                    required_field("zoom_speed", &PanelCameraProjectState::zoom_speed),
                    required_field("max_zoom_speed", &PanelCameraProjectState::max_zoom_speed),
                    required_field("rotate_speed", &PanelCameraProjectState::rotate_speed),
                    required_field("centre_speed", &PanelCameraProjectState::centre_speed),
                    required_field("roll_speed", &PanelCameraProjectState::roll_speed),
                    required_field("translate_speed", &PanelCameraProjectState::translate_speed),
                    required_field("wasd_speed", &PanelCameraProjectState::wasd_speed),
                    required_field("max_wasd_speed", &PanelCameraProjectState::max_wasd_speed),
                    nullable_positive_float_field(
                        "ortho_scale", &PanelCameraProjectState::ortho_scale),
                };
            return fields;
        }

    } // namespace

    SessionJson renderSettingsToProjectJson(
        const RenderSettings& settings) {
        // Earlier readers require the view-owned keys here. The screen chapter
        // also stores independent settings for each view.
        return fields_to_json(settings, render_settings_fields());
    }

    lfs::Result<RenderSettings>
    renderSettingsFromProjectJson(
        const SessionJson& json,
        const RenderSettings& base) {
        if (!json.is_object()) {
            return fail<RenderSettings>(
                lfs::ErrorCode::DataLoss,
                "VIEW.render_settings must be an object",
                "VIEW.render_settings");
        }
        if (json.contains("gut")) {
            return fail<RenderSettings>(
                lfs::ErrorCode::DataLoss,
                "The derived gut compatibility mirror is forbidden in VIEW",
                "VIEW.render_settings.gut");
        }

        RenderSettings settings = base;
        // Native-size comparison is temporary inspection state, never project state.
        settings.gt_comparison_actual_size = false;
        const RenderSettings defaults;
        settings.chromatic_aberration_enabled = defaults.chromatic_aberration_enabled;
        settings.chromatic_shift = defaults.chromatic_shift;
        settings.chromatic_edge_bias = defaults.chromatic_edge_bias;
        settings.haze_enabled = defaults.haze_enabled;
        settings.haze_mode = defaults.haze_mode;
        settings.haze_strength = defaults.haze_strength;
        settings.haze_visibility = defaults.haze_visibility;
        settings.haze_start = defaults.haze_start;
        settings.haze_variation = defaults.haze_variation;
        settings.haze_scale = defaults.haze_scale;
        settings.haze_turbulence = defaults.haze_turbulence;
        settings.haze_direction = defaults.haze_direction;
        settings.haze_speed = defaults.haze_speed;
        settings.haze_offset_x = defaults.haze_offset_x;
        settings.haze_offset_z = defaults.haze_offset_z;
        settings.haze_color = defaults.haze_color;
        settings.chromatic_reverse = defaults.chromatic_reverse;
        settings.depth_of_field = defaults.depth_of_field;
        settings.aperture_fstop = defaults.aperture_fstop;
        settings.focus_distance = defaults.focus_distance;
        settings.lens_scene_units_per_meter = defaults.lens_scene_units_per_meter;
        settings.focus_point_locked = defaults.focus_point_locked;
        settings.show_focus_point = defaults.show_focus_point;
        settings.focus_point = defaults.focus_point;
        if (auto status = read_fields(
                json,
                settings,
                "VIEW.render_settings",
                render_settings_fields());
            !status) {
            return std::move(status).error();
        }
        // Earlier outline projects shared the center-marker color. Preserve
        // their appearance while new projects save an independent color.
        if (!json.contains("selection_outline_color"))
            settings.selection_outline_color = settings.selection_color_center_marker;
        settings.gut = lfs::rendering::isGutBackend(settings.raster_backend);
        return settings;
    }

    bool isProjectEnvironmentModeExplicit(
        const SessionJson& render_settings_json,
        const EnvironmentBackgroundMode mode) {
        if (const auto explicit_flag =
                scalar<bool>(render_settings_json, "environment_mode_explicit")) {
            return *explicit_flag;
        }
        return mode != EnvironmentBackgroundMode::SolidColor;
    }

    PanelCameraProjectState
    capturePanelCameraProjectState(
        const Viewport& viewport,
        const std::optional<float> fallback_ortho_scale) {
        const auto& camera = viewport.camera;
        std::optional<float> scale = fallback_ortho_scale;
        if (scale && (!std::isfinite(*scale) || *scale <= 0.0f))
            scale.reset();
        std::optional<float> extent;
        if (scale && viewport.windowSize.y > 0)
            extent = static_cast<float>(viewport.windowSize.y) / *scale;
        return {
            .rotation = matrix_array(camera.R),
            .translation = vector_array(camera.t),
            .pivot = vector_array(camera.pivot),
            .home_rotation =
                matrix_array(camera.home_R),
            .home_translation =
                vector_array(camera.home_t),
            .home_pivot =
                vector_array(camera.home_pivot),
            .home_saved = camera.home_saved,
            .zoom_speed = camera.zoomSpeed,
            .max_zoom_speed = camera.maxZoomSpeed,
            .rotate_speed = camera.rotateSpeed,
            .centre_speed =
                camera.rotateCenterSpeed,
            .roll_speed = camera.rotateRollSpeed,
            .translate_speed =
                camera.translateSpeed,
            .wasd_speed = camera.wasdSpeed,
            .max_wasd_speed = camera.maxWasdSpeed,
            .ortho_scale =
                scale,
            .ortho_extent_world = extent,
            .home_ortho_extent_world = camera.home_ortho_extent_world,
        };
    }

    void applyPanelCameraProjectState(
        Viewport& viewport,
        ViewSettings& settings,
        const PanelCameraProjectState& state) {
        viewport.setViewMatrix(
            array_matrix(state.rotation),
            array_vector(state.translation));
        auto& camera = viewport.camera;
        camera.pivot = array_vector(state.pivot);
        camera.home_R =
            array_matrix(state.home_rotation);
        camera.home_t =
            array_vector(state.home_translation);
        camera.home_pivot =
            array_vector(state.home_pivot);
        camera.home_saved = state.home_saved;
        camera.home_ortho_extent_world = state.home_ortho_extent_world;
        camera.zoomSpeed = state.zoom_speed;
        camera.maxZoomSpeed = state.max_zoom_speed;
        camera.rotateSpeed = state.rotate_speed;
        camera.rotateCenterSpeed =
            state.centre_speed;
        camera.rotateRollSpeed = state.roll_speed;
        camera.translateSpeed =
            state.translate_speed;
        camera.wasdSpeed = state.wasd_speed;
        camera.maxWasdSpeed =
            state.max_wasd_speed;
        if (state.ortho_scale)
            settings.ortho_scale = *state.ortho_scale;
        if (state.ortho_extent_world && viewport.windowSize.y > 0)
            settings.ortho_scale = static_cast<float>(viewport.windowSize.y) / *state.ortho_extent_world;
        camera.clearTransientMotion();
    }

    SessionJson panelCameraProjectStateToJson(
        const std::string_view panel,
        const PanelCameraProjectState& state) {
        Json result{{"panel", panel}};
        append_fields(result, state, panel_camera_fields());
        if (state.ortho_extent_world)
            result["ortho_extent_world"] = *state.ortho_extent_world;
        if (state.home_ortho_extent_world)
            result["home_ortho_extent_world"] = *state.home_ortho_extent_world;
        return result;
    }

    lfs::Result<PanelCameraProjectState>
    panelCameraProjectStateFromJson(
        const SessionJson& json) {
        if (!json.is_object()) {
            return fail<PanelCameraProjectState>(
                lfs::ErrorCode::DataLoss,
                "Panel camera state must be an object",
                "VIEW.panel_cameras");
        }

        PanelCameraProjectState state;
        if (auto status = read_fields(
                json,
                state,
                "VIEW.panel_cameras",
                panel_camera_fields());
            !status) {
            return std::move(status).error();
        }

        // Optional world extents: of the view, and of a home view saved in orthographic
        // projection. Projects from before either was saved have none.
        const std::pair<const char*, std::optional<float> PanelCameraProjectState::*> extents[] = {
            {"ortho_extent_world", &PanelCameraProjectState::ortho_extent_world},
            {"home_ortho_extent_world", &PanelCameraProjectState::home_ortho_extent_world},
        };
        for (const auto& [key, member] : extents) {
            const auto extent = json.find(key);
            if (extent == json.end() || extent->is_null())
                continue;
            if (!extent->is_number() || !std::isfinite(extent->get<float>()) || extent->get<float>() <= 0.0f)
                return fail<PanelCameraProjectState>(lfs::ErrorCode::DataLoss,
                                                     "Orthographic view extent must be positive and finite",
                                                     std::string("VIEW.panel_cameras.") + key);
            state.*member = extent->get<float>();
        }

        constexpr std::array positive_speeds = {
            &PanelCameraProjectState::zoom_speed,
            &PanelCameraProjectState::max_zoom_speed,
            &PanelCameraProjectState::rotate_speed,
            &PanelCameraProjectState::centre_speed,
            &PanelCameraProjectState::roll_speed,
            &PanelCameraProjectState::translate_speed,
            &PanelCameraProjectState::wasd_speed,
            &PanelCameraProjectState::max_wasd_speed,
        };
        if (std::ranges::any_of(
                positive_speeds,
                [&](const auto member) {
                    return state.*member <= 0.0f;
                })) {
            return fail<PanelCameraProjectState>(
                lfs::ErrorCode::DataLoss,
                "Panel camera speeds must be positive",
                "VIEW.panel_cameras");
        }
        return state;
    }

    namespace {

        bool contains_imgui_token(
            const Json& value) {
            if (value.is_string()) {
                auto text = value.get<std::string>();
                std::ranges::transform(
                    text, text.begin(),
                    [](const unsigned char character) {
                        return static_cast<char>(
                            std::tolower(character));
                    });
                return text.find("imgui") !=
                       std::string::npos;
            }
            if (value.is_array()) {
                return std::ranges::any_of(
                    value, contains_imgui_token);
            }
            if (!value.is_object())
                return false;
            for (const auto& [key, child] :
                 value.items()) {
                auto normalized = key;
                std::ranges::transform(
                    normalized, normalized.begin(),
                    [](const unsigned char character) {
                        return static_cast<char>(
                            std::tolower(character));
                    });
                if (normalized.find("imgui") !=
                        std::string::npos ||
                    contains_imgui_token(child)) {
                    return true;
                }
            }
            return false;
        }

        bool object_contains_gui_global_field(const Json& value) {
            if (!value.is_object())
                return false;
            for (auto item = value.cbegin(); item != value.cend(); ++item) {
                auto normalized = item.key();
                std::ranges::transform(
                    normalized, normalized.begin(),
                    [](const unsigned char character) {
                        return static_cast<char>(
                            std::tolower(character));
                    });
                if (std::ranges::find(
                        lfs::io::project::
                            kUserGlobalGuiFieldKeys,
                        std::string_view(normalized)) !=
                    lfs::io::project::
                        kUserGlobalGuiFieldKeys
                            .end()) {
                    return true;
                }
            }
            return false;
        }

        bool contains_gui_global_field(const Json& root) {
            if (object_contains_gui_global_field(root))
                return true;
            bool found = false;
            lfs::io::project::for_each_fixed_arrangement_payload(
                root, [&](const Json& payload) {
                    found = found || object_contains_gui_global_field(payload);
                });
            return found;
        }

        lfs::Result<void> validate_gui_runtime(
            const Json& root) {
            if (contains_imgui_token(root)) {
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "GUIL must be framework-agnostic and cannot contain ImGui state",
                    "GUIL");
            }
            if (contains_gui_global_field(root)) {
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "GUIL contains user-global theme, language, UI/DPI scale, or HUD state",
                    "GUIL");
            }
            const auto layouts =
                find_required_array(root, "layouts");
            if (layouts == root.end())
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "GUIL layouts are missing",
                    "GUIL.layouts");
            bool has_screen = false;
            bool has_fixed = false;
            bool has_registry = false;
            bool has_console = false;
            Json screen_payload;
            for (const auto& layout : *layouts) {
                const auto areas =
                    find_required_array(
                        layout, "areas");
                if (areas == layout.end())
                    continue;
                for (const auto& area : *areas) {
                    const auto spaces =
                        find_required_array(
                            area, "spaces");
                    if (spaces == area.end())
                        continue;
                    for (const auto& space :
                         *spaces) {
                        const auto type =
                            scalar<std::string>(
                                space, "type");
                        if (!type)
                            continue;
                        has_screen |=
                            *type == "screen";
                        has_fixed |=
                            *type ==
                            "fixed_arrangement";
                        has_registry |=
                            *type ==
                            "panel_registry";
                        has_console |=
                            *type ==
                            "python_console";
                        if (*type == "screen") {
                            const auto payload =
                                space.find("opaque_payload");
                            if (payload != space.end())
                                screen_payload = *payload;
                        }
                    }
                }
            }
            if ((!has_screen && !has_fixed) || !has_registry ||
                !has_console) {
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "GUIL v1 requires a screen or fixed_arrangement space, plus panel_registry and python_console",
                    "GUIL.layouts.areas.spaces");
            }
            if (has_screen) {
                screen::EditorTypeRegistry registry;
                screen::registerBuiltinEditorTypes(registry);
                if (!screen::Screen::load(screen_payload, registry)) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "GUIL screen JSON is malformed",
                        "GUIL.layouts.areas.spaces.screen");
                }
            }
            return {};
        }

        lfs::Result<void> validate_editor_runtime(
            const Json& root) {
            const auto files =
                find_required_array(
                    root, "open_files");
            if (files == root.end())
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "EDTR open_files are missing",
                    "EDTR.open_files");
            constexpr std::size_t
                max_embedded_buffer_bytes =
                    64U * 1024U * 1024U;
            for (const auto& file : *files) {
                if (!file.is_object())
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "EDTR file entry is not an object",
                        "EDTR.open_files");
                if (const auto buffer =
                        scalar<std::string>(
                            file,
                            "embedded_buffer");
                    buffer &&
                    buffer->size() >
                        max_embedded_buffer_bytes) {
                    return fail<void>(
                        lfs::ErrorCode::ResourceExhausted,
                        "Embedded editor buffer exceeds the 64 MiB safety bound",
                        "EDTR.open_files.embedded_buffer");
                }
                if (const auto folds =
                        find_required_array(
                            file, "folds");
                    folds != file.end()) {
                    for (const auto& fold : *folds) {
                        if (!fold.is_object())
                            return fail<void>(
                                lfs::ErrorCode::DataLoss,
                                "EDTR fold entry is not an object",
                                "EDTR.open_files.folds");
                    }
                }
            }
            return {};
        }

        lfs::Result<void> validate_view_runtime(
            const Json& root) {
            if (const auto fov = root.find("long_axis_fov_degrees"); fov != root.end() && !fov->is_null()) {
                if (!fov->is_number() || !std::isfinite(fov->get<float>()) ||
                    fov->get<float>() < 1.0f || fov->get<float>() > 179.0f)
                    return fail<void>(lfs::ErrorCode::DataLoss,
                                      "Long-axis field of view must be between 1 and 179 degrees",
                                      "VIEW.long_axis_fov_degrees");
            }
            const auto settings_it =
                find_required_object(
                    root, "render_settings");
            if (settings_it == root.end())
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "VIEW render settings are missing",
                    "VIEW.render_settings");
            auto settings =
                renderSettingsFromProjectJson(
                    *settings_it);
            if (!settings)
                return lfs::Status::failure(
                    std::move(settings).error());

            // Camera state in GUIL owns independent views. VIEW also retains
            // the legacy two-panel fallback for earlier readers.
            if (const auto cameras = root.find("panel_cameras");
                cameras != root.end()) {
                if (!cameras->is_array() || cameras->empty() || cameras->size() > 2) {
                    return fail<void>(lfs::ErrorCode::DataLoss,
                                      "VIEW legacy panel cameras are malformed",
                                      "VIEW.panel_cameras");
                }
                for (const auto& camera : *cameras) {
                    auto parsed = panelCameraProjectStateFromJson(camera);
                    if (!parsed)
                        return lfs::Status::failure(std::move(parsed).error());
                }
            }

            const auto bookmarks =
                find_required_array(
                    root, "camera_bookmarks");
            if (bookmarks == root.end())
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "VIEW camera bookmarks are missing",
                    "VIEW.camera_bookmarks");
            for (const auto& bookmark : *bookmarks) {
                if (!scalar<std::string>(
                        bookmark, "id") ||
                    !scalar<std::string>(
                        bookmark, "name")) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "VIEW camera bookmark needs id and name",
                        "VIEW.camera_bookmarks");
                }
                auto parsed =
                    panelCameraProjectStateFromJson(
                        bookmark);
                if (!parsed)
                    return lfs::Status::failure(
                        std::move(parsed).error());
            }
            return {};
        }

        lfs::Result<void> validate_sequencer_runtime(
            const Json& root) {
            const auto timeline_it =
                find_required_object(
                    root, "timeline");
            if (timeline_it == root.end())
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "SEQR inline timeline is missing",
                    "SEQR.timeline");
            lfs::sequencer::Timeline timeline;
            const auto standard_json =
                nlohmann::json::parse(
                    timeline_it->dump());
            if (!timeline.loadFromJson(
                    standard_json)) {
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "SEQR inline timeline failed semantic validation",
                    "SEQR.timeline");
            }
            const auto clips =
                find_required_array(
                    root, "ply_sequences");
            if (clips == root.end())
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "SEQR PLY clips are missing",
                    "SEQR.ply_sequences");
            for (const auto& clip : *clips) {
                const auto fps =
                    scalar<float>(clip, "fps");
                const auto frames =
                    find_required_array(
                        clip, "frames");
                if (!fps || *fps < MIN_SEQUENCE_FPS ||
                    *fps > MAX_SEQUENCE_FPS ||
                    frames == clip.end()) {
                    return fail<void>(
                        lfs::ErrorCode::DataLoss,
                        "SEQR PLY clip has invalid FPS or frame list",
                        "SEQR.ply_sequences");
                }
                for (const auto& frame : *frames) {
                    const auto uuid =
                        scalar<std::string>(
                            frame, "node_uuid");
                    if (!scalar<std::string>(
                            frame, "locator") ||
                        !scalar<std::string>(
                            frame, "node_name") ||
                        !uuid ||
                        !lfs::core::Uuid::from_string(
                            *uuid)) {
                        return fail<void>(
                            lfs::ErrorCode::DataLoss,
                            "SEQR PLY frame identity is invalid",
                            "SEQR.ply_sequences.frames");
                    }
                }
            }
            const auto playhead =
                scalar<float>(root, "playhead");
            const auto speed =
                scalar<float>(
                    root, "playback_speed");
            if (!playhead || !speed) {
                return fail<void>(
                    lfs::ErrorCode::DataLoss,
                    "SEQR playhead or playback speed is invalid",
                    "SEQR");
            }

            if (const auto preferences = find_required_object(root, "preferences");
                preferences != root.end()) {
                const auto reconstruction = preferences->find("reconstruction");
                if (reconstruction != preferences->end()) {
                    if (!reconstruction->is_object()) {
                        return fail<void>(
                            lfs::ErrorCode::DataLoss,
                            "SEQR video reconstruction selection must be an object",
                            "SEQR.preferences.reconstruction");
                    }
                    if (const auto selection =
                            lfs::io::video::deserializeVideoReconstructionSelection(
                                reconstruction->dump());
                        !selection && selection.error().issue !=
                                          lfs::io::video::VideoReconstructionSelectionIssue::UnsupportedVersion) {
                        return fail<void>(
                            lfs::ErrorCode::DataLoss,
                            selection.error().message,
                            "SEQR.preferences.reconstruction");
                    }
                }
            }
            return {};
        }

        std::vector<PreparedGuiSessionRestore::UnsupportedSetting>
        collectUnsupportedSessionSettings(
            const Json& gui, const Json& view, const Json& sequencer);

        bool namesPluginItem(const PreparedGuiSessionRestore::UnsupportedSetting& setting) {
            static constexpr std::array<std::string_view, 3> registry_paths{
                "tools.active_tool_id",
                "panel_registry.active_tabs.main_panel",
                "fixed_arrangement.bottom_dock_active_tab"};
            const std::string_view value = setting.value;
            return std::ranges::find(registry_paths, setting.path) != registry_paths.end() &&
                   !value.starts_with("builtin.") && !value.starts_with("lfs.") && !value.starts_with("native.");
        }

    } // namespace

    lfs::Result<PreparedGuiSessionRestore>
    prepareGuiSessionRestore(
        lfs::io::project::ProjectSessionChapters
            chapters,
        const lfs::io::project::ReferencesChapter*
            references,
        const std::filesystem::path& project_root) {
        if (auto valid =
                chapters.gui_layout.validate();
            !valid)
            return std::move(valid).error();
        if (auto valid = chapters.shaders.validate(); !valid)
            return std::move(valid).error();
        if (auto valid = chapters.editor.validate();
            !valid)
            return std::move(valid).error();
        if (auto valid = chapters.view.validate();
            !valid)
            return std::move(valid).error();
        if (auto valid =
                chapters.sequencer.validate();
            !valid)
            return std::move(valid).error();
        if (auto valid = chapters.nodes.validate(); !valid)
            return std::move(valid).error();
        if (auto valid = chapters.metrics.validate();
            !valid)
            return std::move(valid).error();

        auto gui = chapter_root(
            chapters.gui_layout.dom(), "GUIL");
        if (!gui)
            return std::move(gui).error();
        if (auto valid = validate_gui_runtime(*gui);
            !valid)
            return std::move(valid).error();

        auto editor = chapter_root(
            chapters.editor.dom(), "EDTR");
        if (!editor)
            return std::move(editor).error();
        if (auto valid =
                validate_editor_runtime(*editor);
            !valid)
            return std::move(valid).error();

        auto view = chapter_root(
            chapters.view.dom(), "VIEW");
        if (!view)
            return std::move(view).error();
        if (auto valid = validate_view_runtime(*view);
            !valid)
            return std::move(valid).error();

        auto sequencer = chapter_root(
            chapters.sequencer.dom(), "SEQR");
        if (!sequencer)
            return std::move(sequencer).error();
        if (auto valid =
                validate_sequencer_runtime(
                    *sequencer);
            !valid)
            return std::move(valid).error();

        PreparedGuiSessionRestore prepared{
            .chapters = std::move(chapters),
            .unsupported_settings = {}};
        prepared.unsupported_settings =
            collectUnsupportedSessionSettings(
                *gui, *view, *sequencer);
        // A plugin's tool or panel is missing whenever the plugin is not loaded,
        // which says nothing about a newer version. Saving still keeps the value.
        std::erase_if(prepared.unsupported_settings, namesPluginItem);
        if (references) {
            const auto env_uuid_json =
                prepared.chapters.view.dom().get_json(
                    "render_settings.environment_reference_uuid");
            if (env_uuid_json &&
                env_uuid_json->is_string()) {
                if (const auto uuid =
                        lfs::core::Uuid::from_string(
                            env_uuid_json
                                ->get<std::string>());
                    uuid && !uuid->is_nil()) {
                    prepared.environment_map_path =
                        lfs::io::project::
                            resolve_path_reference(
                                *references,
                                project_root,
                                *uuid);
                }
            }
            const auto clips_json =
                prepared.chapters.sequencer.dom()
                    .get_json("ply_sequences");
            if (clips_json && clips_json->is_array()) {
                auto& directories = prepared.ply_sequence_directories;
                directories.reserve(clips_json->size());
                for (const auto& clip : *clips_json) {
                    const auto hint = lfs::core::utf8_to_path(scalar<std::string>(clip, "directory_hint").value_or(std::string{}));
                    std::optional<std::filesystem::path> directory;
                    if (const auto ref = clip.find("directory_reference_uuid"); ref != clip.end() && ref->is_string()) {
                        if (const auto uuid = lfs::core::Uuid::from_string(ref->get<std::string>()); uuid && !uuid->is_nil())
                            directory = lfs::io::project::resolve_path_reference(*references, project_root, *uuid);
                    }
                    if (!directory && !hint.empty())
                        directory = hint.is_relative() && !project_root.empty() ? project_root / hint : hint;
                    directories.push_back(std::move(directory));
                }
            }
        }
        return prepared;
    }

    bool pluginPreloadTerminalForGuiPanels(
        const bool start_attempted,
        const std::string_view state) noexcept {
        if (!start_attempted)
            return false;
        return state == "completed" ||
               state == "cancelled" ||
               state == "not_started";
    }

    lfs::Result<void>
    GuiSessionRestoreCoordinator::stage(
        lfs::io::project::ProjectSessionChapters
            chapters) {
        auto prepared =
            prepareGuiSessionRestore(
                std::move(chapters));
        if (!prepared)
            return lfs::Status::failure(
                std::move(prepared).error());
        prepared->ticket = ++next_ticket_;
        pending_ticket_ = prepared->ticket;
        pending_ = std::move(*prepared);
        return {};
    }

    GuiSessionRestoreTicket GuiSessionRestoreCoordinator::stagePrepared(
        PreparedGuiSessionRestore prepared) {
        prepared.ticket = ++next_ticket_;
        pending_ticket_ = prepared.ticket;
        pending_ = std::move(prepared);
        return pending_ticket_;
    }

    void GuiSessionRestoreCoordinator::
        onFirstGuiFrame() {
        first_gui_frame_ready_ = true;
    }

    void GuiSessionRestoreCoordinator::onPanelsReady(
        const std::uint64_t
            registration_revision) {
        panels_ready_ = true;
        panels_registration_revision_ =
            registration_revision;
    }

    bool GuiSessionRestoreCoordinator::ready()
        const noexcept {
        return pending_.has_value() &&
               first_gui_frame_ready_ &&
               panels_ready_;
    }

    std::optional<PreparedGuiSessionRestore>
    GuiSessionRestoreCoordinator::takeReady(const bool scene_ready) {
        if (pending_ && !scene_ready) {
            const auto files = pending_->chapters.editor.dom().get_json("open_files");
            if (!pending_->chapters.shaders.dom().get_json("assets")->empty() ||
                (files && std::ranges::any_of(*files, [](const auto& file) { return file.contains("kind") && file["kind"] == "shader"; })))
                return std::nullopt;
        }
        if (!ready())
            return std::nullopt;
        auto result = std::move(pending_);
        pending_.reset();
        pending_ticket_ = 0;
        return result;
    }

    void GuiSessionRestoreCoordinator::clear() noexcept {
        pending_.reset();
        pending_ticket_ = 0;
    }

    namespace {

        std::string panel_space_name(
            const gui::PanelSpace space) {
            switch (space) {
            case gui::PanelSpace::SidePanel:
                return "side_panel";
            case gui::PanelSpace::Floating:
                return "floating";
            case gui::PanelSpace::ViewportOverlay:
                return "viewport_overlay";
            case gui::PanelSpace::MainPanelTab:
                return "main_panel_tab";
            case gui::PanelSpace::SceneHeader:
                return "scene_header";
            case gui::PanelSpace::BottomArea:
                return "bottom_dock";
            case gui::PanelSpace::LeftArea:
                return "left_dock";
            case gui::PanelSpace::StatusBar:
                return "status_bar";
            }
            return "floating";
        }

        std::optional<gui::PanelSpace>
        panel_space_from_name(
            const std::string_view name) {
            if (name == "side_panel")
                return gui::PanelSpace::SidePanel;
            if (name == "floating")
                return gui::PanelSpace::Floating;
            if (name == "viewport_overlay")
                return gui::PanelSpace::ViewportOverlay;
            if (name == "main_panel_tab")
                return gui::PanelSpace::MainPanelTab;
            if (name == "scene_header")
                return gui::PanelSpace::SceneHeader;
            if (name == "bottom_dock")
                return gui::PanelSpace::BottomArea;
            if (name == "left_dock")
                return gui::PanelSpace::LeftArea;
            if (name == "status_bar")
                return gui::PanelSpace::StatusBar;
            return std::nullopt;
        }

        Json finite_or_null(const float value) {
            return std::isfinite(value)
                       ? Json(value)
                       : Json(nullptr);
        }

        struct LegacyLayoutState {
            bool show_sequencer = false;
            std::string active_tab_id;
        };

        const auto& fixed_layout_fields() {
            static const std::vector<
                JsonField<LegacyLayoutState>>
                fields{
                    optional_field("sequencer_visible", &LegacyLayoutState::show_sequencer),
                };
            return fields;
        }

        const auto& panel_fields() {
            using Panel = gui::PanelProjectState;
            const auto nullable_float = [](
                                            const std::string_view name,
                                            float Panel::*member) {
                return custom_field<Panel>(
                    name,
                    [member](const Panel& panel) {
                        return finite_or_null(panel.*member);
                    },
                    [member](const Json& json,
                             Panel& panel,
                             std::string_view,
                             const std::string_view field) {
                        panel.*member =
                            scalar<float>(json, field).value_or(NAN);
                        return lfs::Result<void>{};
                    });
            };
            static const std::vector<JsonField<Panel>> fields{
                optional_field("id", &Panel::id),
                optional_field("parent_id", &Panel::parent_id),
                custom_field<Panel>(
                    "space",
                    [](const Panel& panel) {
                        return Json(panel_space_name(panel.space));
                    },
                    [](const Json& json,
                       Panel& panel,
                       std::string_view,
                       const std::string_view field) {
                        if (const auto name =
                                scalar<std::string>(json, field)) {
                            if (const auto space =
                                    panel_space_from_name(*name)) {
                                panel.space = *space;
                            }
                        }
                        return lfs::Result<void>{};
                    }),
                optional_field("order", &Panel::order),
                optional_field("enabled", &Panel::enabled),
                nullable_float("float_x", &Panel::float_x),
                nullable_float("float_y", &Panel::float_y),
                optional_field("float_user_height", &Panel::float_user_height),
                optional_field("float_last_bounds_valid", &Panel::float_last_bounds_valid),
                optional_field("float_last_x", &Panel::float_last_x),
                optional_field("float_last_y", &Panel::float_last_y),
                optional_field("float_last_w", &Panel::float_last_w),
                optional_field("float_last_h", &Panel::float_last_h),
                optional_field("float_auto_center", &Panel::float_auto_center),
                optional_field("float_stack_order", &Panel::float_stack_order),
            };
            return fields;
        }

        std::string video_preset_name(
            const lfs::io::video::VideoPreset preset) {
            using lfs::io::video::VideoPreset;
            switch (preset) {
            case VideoPreset::YOUTUBE_1080P:
                return "youtube_1080p";
            case VideoPreset::YOUTUBE_4K:
                return "youtube_4k";
            case VideoPreset::HD_720P:
                return "hd_720p";
            case VideoPreset::TIKTOK:
                return "tiktok";
            case VideoPreset::TIKTOK_HD:
                return "tiktok_hd";
            case VideoPreset::INSTAGRAM_SQUARE:
                return "instagram_square";
            case VideoPreset::INSTAGRAM_PORTRAIT:
                return "instagram_portrait";
            case VideoPreset::CUSTOM:
                return "custom";
            }
            return "youtube_1080p";
        }

        std::optional<lfs::io::video::VideoPreset>
        video_preset_from_name(const std::string_view name) {
            using lfs::io::video::VideoPreset;
            if (name == "youtube_1080p")
                return VideoPreset::YOUTUBE_1080P;
            if (name == "youtube_4k")
                return VideoPreset::YOUTUBE_4K;
            if (name == "hd_720p")
                return VideoPreset::HD_720P;
            if (name == "tiktok")
                return VideoPreset::TIKTOK;
            if (name == "tiktok_hd")
                return VideoPreset::TIKTOK_HD;
            if (name == "instagram_square")
                return VideoPreset::INSTAGRAM_SQUARE;
            if (name == "instagram_portrait")
                return VideoPreset::INSTAGRAM_PORTRAIT;
            if (name == "custom")
                return VideoPreset::CUSTOM;
            return std::nullopt;
        }

        const auto& sequencer_preference_fields() {
            using Preferences = gui::panels::SequencerUIState;
            static const std::vector<JsonField<Preferences>> fields{
                optional_field("snap_to_grid", &Preferences::snap_to_grid),
                optional_field("snap_interval", &Preferences::snap_interval),
                optional_field("follow_playback", &Preferences::follow_playback),
                optional_field("show_pip_preview", &Preferences::show_pip_preview),
                optional_field("pip_preview_scale", &Preferences::pip_preview_scale),
                optional_field("show_film_strip", &Preferences::show_film_strip),
                custom_field<Preferences>(
                    "preset",
                    [](const Preferences& prefs) {
                        return Json(video_preset_name(prefs.preset));
                    },
                    [](const Json& json,
                       Preferences& prefs,
                       std::string_view,
                       const std::string_view field) {
                        if (const auto name =
                                scalar<std::string>(json, field)) {
                            if (const auto parsed =
                                    video_preset_from_name(*name)) {
                                prefs.preset = *parsed;
                            } else {
                                prefs.preset = lfs::io::video::VideoPreset::CUSTOM;
                            }
                        }
                        return lfs::Result<void>{};
                    }),
                optional_field("custom_width", &Preferences::custom_width),
                optional_field("custom_height", &Preferences::custom_height),
                optional_field("camera_width", &Preferences::camera_width),
                optional_field("camera_height", &Preferences::camera_height),
                // Older readers only know the integer key; keep it usable.
                custom_field<Preferences>(
                    "framerate",
                    [](const Preferences& prefs) {
                        const int denominator = std::max(prefs.framerate_denominator, 1);
                        return Json(std::clamp<int64_t>((int64_t{prefs.framerate} + denominator / 2) / denominator, 1, 1000));
                    },
                    [](const Json& json, Preferences& prefs, std::string_view, const std::string_view field) {
                        if (const auto value = scalar<int>(json, field))
                            prefs.framerate = *value;
                        return lfs::Result<void>{};
                    }),
                optional_field("framerate_numerator", &Preferences::framerate),
                optional_field("framerate_denominator", &Preferences::framerate_denominator),
                optional_field("export_fit", &Preferences::export_fit),
                optional_field("quality", &Preferences::quality),
            };
            return fields;
        }

        std::string selection_submode_name(
            const SelectionSubMode mode) {
            switch (mode) {
            case SelectionSubMode::Centers:
                return "centers";
            case SelectionSubMode::Rectangle:
                return "rectangle";
            case SelectionSubMode::Polygon:
                return "polygon";
            case SelectionSubMode::Lasso:
                return "lasso";
            case SelectionSubMode::Rings:
                return "rings";
            case SelectionSubMode::Color:
                return "color";
            case SelectionSubMode::Box:
                return "box";
            case SelectionSubMode::Sphere:
                return "sphere";
            }
            return "centers";
        }

        std::optional<SelectionSubMode>
        selection_submode_from_name(
            const std::string_view name) {
            if (name == "centers")
                return SelectionSubMode::Centers;
            if (name == "rectangle")
                return SelectionSubMode::Rectangle;
            if (name == "polygon")
                return SelectionSubMode::Polygon;
            if (name == "lasso")
                return SelectionSubMode::Lasso;
            if (name == "rings")
                return SelectionSubMode::Rings;
            if (name == "color")
                return SelectionSubMode::Color;
            if (name == "box")
                return SelectionSubMode::Box;
            if (name == "sphere")
                return SelectionSubMode::Sphere;
            return std::nullopt;
        }

        std::string gizmo_operation_name(
            const gui::GizmoOperation operation) {
            switch (operation) {
            case gui::GizmoOperation::Translate:
                return "translate";
            case gui::GizmoOperation::Rotate:
                return "rotate";
            case gui::GizmoOperation::Scale:
                return "scale";
            }
            return "translate";
        }

        std::string transform_space_name(
            const TransformSpace space) {
            return space == TransformSpace::World
                       ? "world"
                       : "local";
        }

        std::string pivot_mode_name(
            const PivotMode mode) {
            return mode == PivotMode::BoundsCenter
                       ? "bounds_center"
                       : "origin";
        }

        std::string multi_transform_mode_name(
            const gui::MultiTransformMode mode) {
            return mode ==
                           gui::MultiTransformMode::
                               Individual
                       ? "individual"
                       : "selection";
        }

        std::string loop_mode_name(
            const LoopMode mode) {
            switch (mode) {
            case LoopMode::ONCE: return "once";
            case LoopMode::LOOP: return "loop";
            case LoopMode::PING_PONG:
                return "ping_pong";
            }
            return "once";
        }

        template <typename Root>
        Root* find_json_path(Root& root, std::string_view path);

        template <typename Root>
        Root* find_space_payload(Root& root, std::string_view type);

        template <typename Root>
        Root* session_value_path(Root& root, std::string_view chapter,
                                 std::string_view path) {
            if (chapter == "GUIL") {
                const auto separator = path.find('.');
                if (separator == std::string_view::npos)
                    return nullptr;
                auto* payload = find_space_payload(root, path.substr(0, separator));
                return payload ? find_json_path(*payload, path.substr(separator + 1)) : nullptr;
            }
            return find_json_path(root, path);
        }

        struct SessionValueSpec {
            std::string_view chapter;
            std::string_view path;
            std::function<bool(const Json&)> accepts;
            Json fallback;
        };

        const std::vector<SessionValueSpec>& session_value_specs() {
            using Metrics = RenderSettings::CameraMetricsMode;
            using PPISP = RenderSettings::PPISPMode;
            using Environment = EnvironmentBackgroundMode;
            using Comparison = GTComparisonMode;
            using Depth = lfs::rendering::DepthVisualizationMode;
            const auto strings = [](std::initializer_list<std::string_view> values) {
                return [values = std::vector<std::string_view>(values)](const Json& value) {
                    return value.is_string() &&
                           std::ranges::find(values, value.get_ref<const std::string&>()) != values.end();
                };
            };
            const auto integers = [](std::initializer_list<int> values) {
                return [values = std::vector<int>(values)](const Json& value) {
                    return value.is_number_integer() &&
                           std::ranges::find(values, value.get<int>()) != values.end();
                };
            };
            const auto string_parser = [](auto parser) {
                return [parser](const Json& value) {
                    if (!value.is_string())
                        return false;
                    const auto parsed = parser(value.get_ref<const std::string&>());
                    if constexpr (requires { parsed.has_value(); })
                        return parsed.has_value();
                    else
                        return static_cast<bool>(parsed);
                };
            };
            static const std::vector<SessionValueSpec> specs{
                {"VIEW", "split.focused_panel", strings({"left", "right"}), "left"},
                {"VIEW", "navigation.mode", string_parser([](const std::string_view value) {
                     return InputController::cameraNavigationModeFromName(value).has_value();
                 }),
                 "orbit"},
                {"VIEW", "navigation.up_axis", string_parser([](const std::string_view value) {
                     return navigationUpAxisFromName(value).has_value();
                 }),
                 "legacy_y"},
                {"VIEW", "render_settings.raster_backend", string_parser([](const std::string_view value) {
                     return lfs::rendering::isGaussianRasterBackendId(value);
                 }),
                 std::string(lfs::rendering::gaussianRasterBackendId(RenderSettings{}.raster_backend))},
                {"VIEW", "render_settings.camera_metrics_mode", integers({0, 1, 2}), static_cast<int>(Metrics::Off)},
                {"VIEW", "render_settings.transparency_mode", integers({0, 1, 2}), 0},
                {"VIEW", "render_settings.ppisp_mode", integers({0, 1}), static_cast<int>(PPISP::AUTO)},
                {"VIEW", "render_settings.environment_mode", integers({0, 1, 2}), static_cast<int>(Environment::SolidColor)},
                {"VIEW", "render_settings.split_view_mode", integers({0, 1, 2, 3}), static_cast<int>(SplitViewMode::Disabled)},
                {"VIEW", "render_settings.gt_comparison_mode", integers({0, 1, 2, 3}), static_cast<int>(Comparison::RGB)},
                {"VIEW", "render_settings.depth_visualization_mode", integers({0, 1}), static_cast<int>(Depth::Palette)},
                {"VIEW", "tools.selection_submode", string_parser([](const std::string_view value) {
                     return selection_submode_from_name(value).has_value();
                 }),
                 "centers"},
                {"VIEW", "tools.active_tool_id", string_parser([](const std::string_view value) {
                     static constexpr std::array builtins{
                         "builtin.select", "builtin.translate", "builtin.rotate",
                         "builtin.scale", "builtin.mirror", "builtin.align", "builtin.cropbox", "builtin.crop", "builtin.roi"};
                     const auto tools = UnifiedToolRegistry::instance().getAllTools();
                     return std::ranges::find(builtins, value) != builtins.end() ||
                            std::ranges::any_of(tools, [&](const auto* tool) {
                                return tool && tool->id == value;
                            });
                 }),
                 ""},
                {"VIEW", "tools.gizmo_operation", strings({"translate", "rotate", "scale"}), "translate"},
                {"VIEW", "tools.transform_space", strings({"local", "world"}), "local"},
                {"VIEW", "tools.pivot_mode", strings({"origin", "bounds_center"}), "origin"},
                {"VIEW", "tools.multi_transform_mode", strings({"selection", "individual"}), "selection"},
                {"VIEW", "tools.crop_shape", strings({"box", "ellipsoid", "polygon"}), "box"},
                {"VIEW", "tools.crop_operation", strings({"translate", "rotate", "scale"}), "translate"},
                {"SEQR", "loop_mode", strings({"once", "loop", "ping_pong"}), "once"},
                {"SEQR", "preferences.preset", string_parser([](const std::string_view value) {
                     return video_preset_from_name(value).has_value();
                 }),
                 "custom"},
            };
            return specs;
        }

        std::string setting_text(const Json& value) {
            return value.is_string() ? value.get<std::string>() : value.dump();
        }

        std::vector<PreparedGuiSessionRestore::UnsupportedSetting>
        collectUnsupportedSessionSettings(
            const Json& gui, const Json& view, const Json& sequencer) {
            using Unsupported = PreparedGuiSessionRestore::UnsupportedSetting;
            std::vector<Unsupported> result;
            for (const auto& spec : session_value_specs()) {
                const Json& root = spec.chapter == "GUIL"   ? gui
                                   : spec.chapter == "VIEW" ? view
                                                            : sequencer;
                const auto* value = session_value_path(root, spec.chapter, spec.path);
                // A fallback is always supported, e.g. no active tool ("").
                if (!value || *value == spec.fallback || spec.accepts(*value))
                    continue;
                const auto text = setting_text(*value);
                const auto fallback = setting_text(spec.fallback);
                result.push_back({std::format("{}.{}", spec.chapter, spec.path), text, fallback, std::string(spec.chapter), std::string(spec.path), {}});
            }

            if (const auto cameras = find_required_array(view, "panel_cameras");
                cameras != view.end()) {
                bool has_primary = false;
                bool has_secondary = false;
                for (const auto& camera : *cameras) {
                    const auto panel = scalar<std::string>(camera, "panel");
                    has_primary |= panel == "primary";
                    has_secondary |= panel == "secondary";
                }
                for (std::size_t index = 0; index < cameras->size(); ++index) {
                    const auto panel = scalar<std::string>((*cameras)[index], "panel");
                    if (panel && *panel != "primary" && *panel != "secondary") {
                        const auto fallback = !has_primary     ? "primary"
                                              : !has_secondary ? "secondary"
                                              : index == 0     ? "primary"
                                                               : "secondary";
                        has_primary |= fallback == std::string_view("primary");
                        has_secondary |= fallback == std::string_view("secondary");
                        result.push_back({std::format("VIEW.panel_cameras[{}].panel", index),
                                          *panel, fallback, "VIEW", "panel_cameras[].panel",
                                          std::to_string(index)});
                    }
                }
            }
            const auto panel_known_for_space = [](const std::string& id,
                                                  const gui::PanelSpace expected_space) {
                const auto details = gui::PanelRegistry::instance().get_panel(id);
                return details.has_value() &&
                       details->space == expected_space &&
                       details->parent_id.empty();
            };
            if (const auto* panels = find_space_payload(gui, "panel_registry"); panels && panels->is_object()) {
                if (const auto entries = find_required_array(*panels, "panels"); entries != panels->end()) {
                    for (std::size_t index = 0; index < entries->size(); ++index) {
                        const auto space = scalar<std::string>((*entries)[index], "space");
                        if (space && !panel_space_from_name(*space)) {
                            const auto id = scalar<std::string>((*entries)[index], "id");
                            const auto fallback = id
                                                      ? gui::PanelRegistry::instance()
                                                            .default_space_for_panel(*id)
                                                      : std::nullopt;
                            result.push_back({std::format("GUIL.panel_registry.panels[{}].space", index),
                                              *space,
                                              fallback ? panel_space_name(*fallback) : "floating",
                                              "GUIL", "panel_registry.panels",
                                              id.value_or(std::to_string(index))});
                        }
                    }
                }
                if (const auto tabs = find_required_object(*panels, "active_tabs"); tabs != panels->end()) {
                    const auto active = scalar<std::string>(*tabs, "main_panel");
                    if (active && !active->empty()) {
                        const auto available = gui::PanelRegistry::instance()
                                                   .get_panels_for_space(
                                                       gui::PanelSpace::MainPanelTab);
                        if (std::ranges::none_of(available, [&](const auto& panel) {
                                return panel.id == *active;
                            }) &&
                            !panel_known_for_space(*active, gui::PanelSpace::MainPanelTab)) {
                            result.push_back({"GUIL.panel_registry.active_tabs.main_panel",
                                              *active,
                                              available.empty() ? std::string{} : available.front().id,
                                              "GUIL",
                                              "panel_registry.active_tabs.main_panel",
                                              {}});
                        }
                    }
                }
            }
            if (const auto* fixed = find_space_payload(gui, "fixed_arrangement")) {
                const auto bottom_tab = scalar<std::string>(*fixed, "bottom_dock_active_tab");
                if (bottom_tab && !bottom_tab->empty()) {
                    const auto available = gui::PanelRegistry::instance()
                                               .get_panels_for_space(
                                                   gui::PanelSpace::BottomArea);
                    if (std::ranges::none_of(available, [&](const auto& panel) {
                            return panel.id == *bottom_tab;
                        }) &&
                        !panel_known_for_space(*bottom_tab, gui::PanelSpace::BottomArea)) {
                        result.push_back({"GUIL.fixed_arrangement.bottom_dock_active_tab",
                                          *bottom_tab,
                                          available.empty() ? std::string{} : available.front().id,
                                          "GUIL",
                                          "fixed_arrangement.bottom_dock_active_tab",
                                          {}});
                    }
                }
            }
            return result;
        }

        template <typename Root>
        Root* find_json_path(Root& root, const std::string_view path) {
            Root* current = &root;
            std::size_t begin = 0;
            while (begin < path.size()) {
                const auto end = path.find('.', begin);
                const auto key = std::string(path.substr(
                    begin, (end == std::string_view::npos ? path.size() : end) - begin));
                if (!current->is_object())
                    return nullptr;
                auto found = current->find(key);
                if (found == current->end())
                    return nullptr;
                current = &*found;
                if (end == std::string_view::npos)
                    return current;
                begin = end + 1;
            }
            return nullptr;
        }

        bool edit_space_payload(lfs::io::JsonChapterDom& dom, std::string_view type,
                                const std::function<void(Json&)>& edit) {
            auto layouts = dom.get_json("layouts");
            if (!layouts || !layouts->is_array())
                return false;
            Json root{{"layouts", std::move(*layouts)}};
            auto* payload = find_space_payload(root, type);
            if (!payload || !payload->is_object())
                return false;
            edit(*payload);
            return static_cast<bool>(dom.set_json("layouts", std::move(root["layouts"])));
        }

        template <typename Chapters>
        auto* session_dom(Chapters& chapters, std::string_view chapter) {
            if (chapter == "GUIL")
                return &chapters.gui_layout.dom();
            if (chapter == "VIEW")
                return &chapters.view.dom();
            if (chapter == "SEQR")
                return &chapters.sequencer.dom();
            return static_cast<decltype(&chapters.view.dom())>(nullptr);
        }

        std::optional<Json> unsupported_value(
            const lfs::io::JsonChapterDom& dom, const Json& root,
            const PreparedGuiSessionRestore::UnsupportedSetting& setting) {
            if (setting.chapter != "GUIL")
                return dom.get_json(setting.path);
            if (setting.path == "panel_registry.panels") {
                const auto* payload = find_space_payload(root, "panel_registry");
                const auto* panels = payload ? find_json_path(*payload, "panels") : nullptr;
                if (!panels || !panels->is_array())
                    return std::nullopt;
                for (const auto& panel : *panels)
                    if (scalar<std::string>(panel, "id") == setting.identity)
                        if (const auto* space = find_json_path(panel, "space"))
                            return std::optional<Json>{*space};
                return std::nullopt;
            }
            const auto* value = session_value_path(root, setting.chapter, setting.path);
            return value ? std::optional<Json>{*value} : std::nullopt;
        }

        bool restore_unsupported_value(
            lfs::io::JsonChapterDom& dom,
            const PreparedGuiSessionRestore::UnsupportedSetting& setting, const Json& value) {
            if (setting.chapter != "GUIL")
                return static_cast<bool>(dom.set_json(setting.path, value));
            if (setting.path == "panel_registry.panels") {
                return edit_space_payload(dom, "panel_registry", [&](Json& payload) {
                    auto* panels = find_json_path(payload, "panels");
                    if (!panels || !panels->is_array())
                        return;
                    for (auto& panel : *panels)
                        if (scalar<std::string>(panel, "id") == setting.identity) {
                            panel["space"] = value;
                            return;
                        }
                });
            }
            auto layouts = dom.get_json("layouts");
            if (!layouts || !layouts->is_array())
                return false;
            Json root{{"layouts", std::move(*layouts)}};
            auto* field = session_value_path(root, setting.chapter, setting.path);
            if (!field)
                return false;
            *field = value;
            return static_cast<bool>(dom.set_json("layouts", std::move(root["layouts"])));
        }

        void preserveUnsupportedSessionSettings(
            lfs::io::project::ProjectSessionChapters& destination,
            const lfs::io::project::ProjectSessionChapters& source) {
            auto source_roots = std::array{
                chapter_root(source.gui_layout.dom(), "GUIL"),
                chapter_root(source.view.dom(), "VIEW"),
                chapter_root(source.sequencer.dom(), "SEQR")};
            auto destination_roots = std::array{
                chapter_root(destination.gui_layout.dom(), "GUIL"),
                chapter_root(destination.view.dom(), "VIEW"),
                chapter_root(destination.sequencer.dom(), "SEQR")};
            if (std::ranges::any_of(source_roots, [](const auto& root) { return !root; }) ||
                std::ranges::any_of(destination_roots, [](const auto& root) { return !root; }))
                return;
            for (const auto& setting : collectUnsupportedSessionSettings(
                     *source_roots[0], *source_roots[1], *source_roots[2])) {
                const auto* source_dom = session_dom(source, setting.chapter);
                auto* destination_dom = session_dom(destination, setting.chapter);
                const auto index = setting.chapter == "GUIL" ? 0u : setting.chapter == "VIEW" ? 1u
                                                                                              : 2u;
                const auto original = source_dom
                                          ? unsupported_value(*source_dom, *source_roots[index], setting)
                                          : std::nullopt;
                const auto current = destination_dom
                                         ? unsupported_value(*destination_dom, *destination_roots[index], setting)
                                         : std::nullopt;
                const bool changed_to_skysphere =
                    setting.chapter == "VIEW" && setting.path == "render_settings.environment_mode" &&
                    destination_dom &&
                    destination_dom->get<bool>("render_settings.environment_mode_skysphere").value_or(false);
                if (!changed_to_skysphere && original && current && setting_text(*original) == setting.value &&
                    setting_text(*current) == setting.fallback)
                    (void)restore_unsupported_value(*destination_dom, setting, *original);
            }
        }

        Json editor_session_json(
            const editor::PythonEditorSessionState&
                state) {
            Json folds = Json::array();
            for (const auto& fold : state.folds) {
                folds.push_back({
                    {"start_byte", fold.start_byte},
                    {"end_byte", fold.end_byte},
                    {"start_line", fold.start_line},
                    {"end_line", fold.end_line},
                    {"kind", fold.kind},
                    {"collapsed", fold.collapsed},
                });
            }
            return Json{
                {"cursor_byte", state.cursor_byte},
                {"selection_anchor_byte",
                 state.selection_anchor_byte
                     ? Json(
                           *state
                                .selection_anchor_byte)
                     : Json(nullptr)},
                {"scroll",
                 {
                     {"x", state.scroll_x},
                     {"y", state.scroll_y},
                 }},
                {"folds", std::move(folds)},
            };
        }

        template <typename Root>
        Root* find_space_payload(Root& root, const std::string_view type) {
            auto* layouts = find_json_path(root, "layouts");
            if (!layouts || !layouts->is_array())
                return nullptr;
            for (auto& layout : *layouts) {
                if (scalar<bool>(layout, "active") == false)
                    continue;
                auto* areas = find_json_path(layout, "areas");
                if (!areas || !areas->is_array())
                    continue;
                for (auto& area : *areas) {
                    auto* spaces = find_json_path(area, "spaces");
                    if (!spaces || !spaces->is_array())
                        continue;
                    for (auto& space : *spaces) {
                        if (scalar<std::string>(space, "type") != type)
                            continue;
                        return find_json_path(space, "opaque_payload");
                    }
                }
            }
            return nullptr;
        }

    } // namespace

    SessionJson selectionToolProjectStateToJson(const SelectionToolProjectState& state) {
        return Json{
            {"brush_radius", state.brush_radius},
            {"crop_filter", state.crop_filter},
            {"depth_filter", state.depth_filter},
            // The configured range, kept while the filter is off.
            {"depth_near", state.depth_near},
            {"depth_far", state.depth_far},
            {"depth_range_configured", state.depth_range_configured},
            {"restrict_to_selected_nodes", state.restrict_to_selected_nodes},
        };
    }

    SelectionToolProjectState selectionToolProjectStateFromJson(const SessionJson& selection_json) {
        SelectionToolProjectState state{};
        state.brush_radius = scalar<float>(selection_json, "brush_radius").value_or(20.0f);
        state.crop_filter = scalar<bool>(selection_json, "crop_filter").value_or(false);
        state.depth_filter = scalar<bool>(selection_json, "depth_filter").value_or(false);
        const auto depth_near = scalar<float>(selection_json, "depth_near");
        const auto depth_far = scalar<float>(selection_json, "depth_far");
        if (depth_near && depth_far) {
            const auto clamped = clampDepthFilterRange(*depth_near, *depth_far, true);
            state.depth_near = clamped.depth_near;
            state.depth_far = clamped.depth_far;
        }
        const auto configured = scalar<bool>(selection_json, "depth_range_configured");
        state.depth_range_configured =
            configured.has_value() ? *configured : (depth_near.has_value() && depth_far.has_value());
        state.restrict_to_selected_nodes =
            scalar<bool>(selection_json, "restrict_to_selected_nodes").value_or(true);
        return state;
    }

    RenderSettings restoreSelectionDepthFilterRenderSettings(
        const RenderSettings& current_settings,
        const RenderSettings& saved_settings,
        const SelectionToolProjectState& tool_state) {
        auto restored = current_settings;
        restored.crop_filter_for_selection = saved_settings.crop_filter_for_selection;
        restored.depth_filter_enabled = saved_settings.depth_filter_enabled;
        restored.depth_filter_min = saved_settings.depth_filter_min;
        restored.depth_filter_max = saved_settings.depth_filter_max;
        // The tool's range is the state. A box is restored as saved only where the tool does
        // not produce it: a filter an API caller enabled without the tool.
        if (tool_state.depth_filter || !saved_settings.depth_filter_enabled) {
            const auto range = clampDepthFilterRange(
                tool_state.depth_near, tool_state.depth_far, saved_settings.orthographic);
            restored.depth_filter_min.z = -range.depth_far;
            restored.depth_filter_max.z = -range.depth_near;
        }
        restored.depth_filter_transform = saved_settings.depth_filter_transform;
        return restored;
    }

    lfs::Result<
        lfs::io::project::ProjectSessionChapters>
    captureGuiSession(
        const VisualizerImpl& viewer,
        const lfs::io::project::
            ProjectSessionChapters& retained,
        const std::vector<
            CameraBookmarkProjectState>& bookmarks,
        lfs::io::project::ReferencesChapter* references,
        const std::filesystem::path& project_root,
        const std::span<const lfs::core::Uuid>
            omit_node_uuids) {
        auto result = retained;
        if (const auto* service = viewer.getShaderService()) {
            auto snapshot = service->captureProject(retained.shaders, omit_node_uuids);
            if (!snapshot)
                return std::move(snapshot).error();
            result.shaders = std::move(snapshot->chapter);
            result.shader_token = snapshot->token;
        }
        const auto* gui_manager =
            viewer.getGuiManager();
        const auto* rendering_manager =
            viewer.getRenderingManager();
        const auto* input_controller =
            viewer.getInputController();
        if (!gui_manager || !rendering_manager ||
            !input_controller) {
            return fail<
                lfs::io::project::
                    ProjectSessionChapters>(
                lfs::ErrorCode::FailedPrecondition,
                "GUI session capture requires initialized GUI, window, renderer, and input owners",
                "session.capture");
        }
        const lfs::io::project::CaptureOmitFilter
            omit_filter(
                viewer.getScene(), omit_node_uuids);

        const auto& window_states =
            gui_manager->getWindowStates();
        const auto alignment = op::ModelAlignmentOperator::savedViewSession();
        // Alignment drives the camera, split and orthographic zoom of its view while it runs.
        // The project keeps the state that view returns to.
        const screen::Screen saved_screen = viewer.screens().read([&](const screen::Screen& live) {
            screen::Screen copy = live;
            auto* const view = alignment ? copy.view(screen::AreaId{alignment->view}) : nullptr;
            if (view) {
                view->camera = alignment->previous_primary;
                view->settings.split_view_mode = alignment->previous_mode;
                view->settings.split_position = alignment->previous_position;
                view->settings.split_view_offset = alignment->previous_offset;
                view->settings.split_view_left_node_id = alignment->previous_left_node_id;
                view->settings.split_view_right_node_id = alignment->previous_right_node_id;
                view->settings.ortho_scale = alignment->previous_ortho_scale;
            }
            return copy;
        });
        Json screen_payload = saved_screen.save();
        screen_payload["properties"] = Json{
            {"active_tab", gui_manager->screenHost().properties().activeTab()},
            {"scroll", gui_manager->screenHost().properties().scroll()},
        };
        screen_payload["system_console_visible"] =
            window_states.contains("system_console") &&
            window_states.at("system_console");
        {
            const auto tree =
                gui_manager->captureSceneTreeChrome(
                    viewer.getScene());
            Json collapsed = Json::array();
            for (const auto& uuid : tree.collapsed_uuids) {
                const auto parsed =
                    lfs::core::Uuid::from_string(uuid);
                if (parsed && omit_filter.omits(*parsed)) {
                    continue;
                }
                collapsed.push_back(uuid);
            }
            screen_payload["scene_tree"] = Json{
                {"collapsed_uuids", std::move(collapsed)},
                {"models_collapsed", tree.models_collapsed},
                {"filter_text", tree.filter_text},
            };
        }
        // Keep the legacy layout space required by earlier readers alongside
        // the authoritative independent screen layout.
        auto retained_gui = chapter_root(result.gui_layout.dom(), "GUIL");
        if (!retained_gui)
            return std::move(retained_gui).error();
        const auto* retained_fixed = find_space_payload(*retained_gui, "fixed_arrangement");
        Json fixed_payload = retained_fixed ? *retained_fixed : Json::object();
        if (fixed_payload.empty()) {
            auto default_gui = chapter_root(
                lfs::io::project::default_session_chapter_dom(lfs::io::project::SessionJsonChapterKind::GuiLayout),
                "GUIL");
            if (!default_gui)
                return std::move(default_gui).error();
            if (const auto* default_fixed = find_space_payload(*default_gui, "fixed_arrangement"))
                fixed_payload = *default_fixed;
        }
        fixed_payload["left_dock_collapsed"] = screen_payload.value("left_dock_collapsed", false);
        fixed_payload["right_dock_collapsed"] = screen_payload.value("right_dock_collapsed", false);
        fixed_payload["sequencer_visible"] = gui_manager->isSequencerVisible();
        fixed_payload["python_console_visible"] =
            window_states.contains("python_console") && window_states.at("python_console");
        fixed_payload["system_console_visible"] = screen_payload["system_console_visible"];
        fixed_payload["scene_tree"] = screen_payload["scene_tree"];
        Json panels = Json::array();
        for (const auto& panel :
             gui::PanelRegistry::instance()
                 .capture_project_state()) {
            panels.push_back(
                fields_to_json(panel, panel_fields()));
        }
        Json panel_payloads = Json::object();
        for (const auto& [id, text] :
             gui::PanelRegistry::instance()
                 .capture_panel_payloads()) {
            try {
                auto parsed = Json::parse(text);
                if (parsed.is_object())
                    panel_payloads[id] = std::move(parsed);
            } catch (const nlohmann::json::exception&) {
            }
        }
        Json registry_payload{
            {"panels", std::move(panels)},
            {"active_tabs",
             {
                 {"main_panel",
                  std::string{}},
             }},
        };
        if (!panel_payloads.empty())
            registry_payload["panel_payloads"] =
                std::move(panel_payloads);

        Json console_payload{
            {"active_tab", 0},
            {"font_scale", 1.0f},
        };
        if (const auto* console =
                gui::panels::PythonConsoleState::
                    tryGetInstance()) {
            console_payload["active_tab"] =
                console->getActiveTab();
            console_payload["font_scale"] =
                console->getFontScale();
            console_payload["splitter_ratio"] =
                gui::panels::PythonConsoleState::
                    splitterRatio();
        } else {
            console_payload["splitter_ratio"] =
                gui::panels::PythonConsoleState::
                    splitterRatio();
        }

        const Json gui_known{
            {"version", 1},
            {"layouts",
             Json::array({
                 {
                     {"areas",
                      Json::array({
                          {
                              {"rect_or_split_position",
                               {
                                   {"kind", "rect"},
                                   {"x", 0.0f},
                                   {"y", 0.0f},
                                   {"width", 1.0f},
                                   {"height", 1.0f},
                               }},
                              {"active_space",
                               "viewport"},
                              {"spaces",
                               Json::array({
                                   {
                                       {"type", "fixed_arrangement"},
                                       {"version", 1},
                                       {"opaque_payload", fixed_payload},
                                   },
                                   {
                                       {"type",
                                        "screen"},
                                       {"version", 1},
                                       {"opaque_payload",
                                        screen_payload},
                                   },
                                   {
                                       {"type",
                                        "panel_registry"},
                                       {"version", 1},
                                       {"opaque_payload",
                                        registry_payload},
                                   },
                                   {
                                       {"type",
                                        "python_console"},
                                       {"version", 1},
                                       {"opaque_payload",
                                        console_payload},
                                   },
                               })},
                          },
                      })},
                     {"active", true},
                 },
             })},
        };
        if (auto merged =
                result.gui_layout.merge_known_state(
                    gui_known);
            !merged) {
            return std::move(merged).error();
        }
        if (const auto* console =
                gui::panels::PythonConsoleState::
                    tryGetInstance()) {
            const auto* python_editor =
                console->getEditor();
            const auto active_locator =
                console->getScriptPath().empty()
                    ? std::string(
                          "untitled://python")
                    : lfs::core::path_to_utf8(
                          console->getScriptPath());
            editor::
                PythonEditorWorkspaceSessionState
                    workspace;
            if (python_editor) {
                workspace =
                    python_editor
                        ->captureWorkspaceSessionState(
                            active_locator,
                            console
                                ->isModified());
            }

            Json live_files = Json::array();
            bool has_embedded = false;
            for (const auto& open_file :
                 workspace.open_files) {
                Json file{
                    {"locator",
                     open_file.locator},
                    {"modified",
                     open_file.modified},
                };
                const auto session =
                    editor_session_json(
                        open_file.editor);
                for (const auto& [key, value] :
                     session.items()) {
                    file[key] = value;
                }
                bool embed = open_file.modified;
                if (open_file.document.kind == editor::DocumentKind::Shader) {
                    file["kind"] = "shader";
                    auto target = open_file.document.target;
                    if (std::ranges::contains(omit_node_uuids, target.node))
                        target = {};
                    file["target"] = shaders::shaderTarget(target);
                    const auto asset = open_file.document.shader_asset;
                    const auto library = result.shaders.dom().get_json("assets");
                    const auto found = asset ? std::ranges::find_if(*library, [&](const auto& a) { return a["uuid"] == asset->to_string(); }) : library->end();
                    embed = found == library->end() || (*found)["source"] != open_file.text;
                    if (found != library->end())
                        file["shader_id"] = asset->to_string();
                    file["modified"] = embed;
                    if (open_file.modified != embed)
                        file["file_modified"] = open_file.modified;
                }
                if (embed) {
                    file["embedded_buffer"] =
                        open_file.text;
                    file["share_warning"] = true;
                    has_embedded = true;
                }
                live_files.push_back(
                    std::move(file));
            }
            // Identity merge keeps embedded files the live editor does not
            // list, and validation runs before those files are pruned.
            bool retained_secrets = false;
            if (const auto existing_flag =
                    result.editor.dom().get_json(
                        "contains_embedded_secrets");
                existing_flag &&
                existing_flag->is_boolean()) {
                retained_secrets =
                    existing_flag->get<bool>();
            }
            Json editor_known{
                {"version", 2},
                {"open_files", live_files},
                {"active_file",
                 workspace.active_file
                     ? Json(
                           *workspace
                                .active_file)
                     : Json(nullptr)},
                {"vim_mode",
                 workspace.vim_mode},
                {"contains_embedded_secrets",
                 has_embedded || retained_secrets},
            };
            if (auto merged =
                    result.editor.merge_known_state(
                        editor_known);
                !merged) {
                return std::move(merged).error();
            }
            auto files =
                result.editor.dom().get_json(
                    "open_files");
            if (files && files->is_array()) {
                Json current_files = Json::array();
                for (const auto& live_file :
                     workspace.open_files) {
                    const auto found =
                        std::ranges::find_if(
                            *files,
                            [&](const Json&
                                    entry) {
                                return entry
                                           .is_object() &&
                                       entry.value(
                                           "locator",
                                           std::string{}) ==
                                           live_file
                                               .locator;
                            });
                    if (found == files->end()) {
                        continue;
                    }
                    auto entry = *found;
                    const auto known = std::ranges::find_if(live_files, [&](const auto& f) { return f["locator"] == live_file.locator; });
                    if (entry.value("kind", std::string{}) == "shader" || live_file.document.kind == editor::DocumentKind::Shader) {
                        for (const auto* key : {"kind", "shader_id", "target", "file_modified", "embedded_buffer", "share_warning"})
                            if (!known->contains(key))
                                entry.erase(key);
                    }
                    if (!known->contains("embedded_buffer")) {
                        entry.erase(
                            "embedded_buffer");
                        entry.erase(
                            "share_warning");
                    }
                    current_files.push_back(
                        std::move(entry));
                }
                if (auto set =
                        result.editor.dom()
                            .set_json(
                                "open_files",
                                std::move(
                                    current_files));
                    !set) {
                    return std::move(set).error();
                }
            }
            if (auto set =
                    result.editor.dom().set(
                        "contains_embedded_secrets",
                        has_embedded);
                !set) {
                return std::move(set).error();
            }
        }

        auto settings = rendering_manager->getSettings();
        if (const auto* const view = saved_screen.view(saved_screen.activeView())) {
            settings = RenderSettings(settings.scene(), view->settings);
        }
        const auto split_node_uuid_json = [&](const std::optional<int32_t> id) -> Json {
            if (!id || *id == core::NULL_NODE) {
                return Json(nullptr);
            }
            const auto* const node = viewer.getScene().getNodeById(*id);
            if (!node || node->uuid.is_nil() || omit_filter.omits(node->uuid)) {
                return Json(nullptr);
            }
            return Json(node->uuid.to_string());
        };
        Json bookmarks_json = Json::array();
        for (const auto& bookmark : bookmarks) {
            auto item =
                panelCameraProjectStateToJson(
                    "bookmark", bookmark.camera);
            item.erase("panel");
            item["id"] = bookmark.id;
            item["name"] = bookmark.name;
            bookmarks_json.push_back(
                std::move(item));
        }

        const auto& tool_registry =
            UnifiedToolRegistry::instance();
        const auto& gizmo =
            gui_manager->gizmo();
        const auto* selection_tool =
            viewer.getSelectionTool();
        const auto& sequencer_ui =
            gui_manager->getSequencerUIState();
        const auto reconstruction_json =
            lfs::io::video::serializeVideoReconstructionSelection(sequencer_ui.reconstruction);
        if (!reconstruction_json) {
            return fail<lfs::io::project::ProjectSessionChapters>(
                lfs::ErrorCode::InvalidArgument, reconstruction_json.error().message,
                "SEQR.preferences.reconstruction");
        }
        auto project_render_settings =
            renderSettingsToProjectJson(settings);
        project_render_settings["environment_mode_explicit"] =
            rendering_manager->isEnvironmentModeExplicit();
        if (!settings.environment_map_path.empty() &&
            !is_builtin_environment(settings.environment_map_path)) {
            std::optional<lfs::core::Uuid>
                retained_uuid;
            const auto retained_reference =
                result.view.dom().get_json(
                    "render_settings.environment_reference_uuid");
            if (retained_reference &&
                retained_reference->is_string()) {
                retained_uuid =
                    lfs::core::Uuid::from_string(
                        retained_reference
                            ->get<std::string>());
            }
            if (references) {
                auto minted =
                    lfs::io::project::
                        upsert_path_reference(
                            *references,
                            project_root,
                            lfs::core::utf8_to_path(
                                settings
                                    .environment_map_path),
                            "view.environment",
                            "environment_map",
                            retained_uuid);
                if (minted) {
                    project_render_settings
                        ["environment_reference_uuid"] =
                            minted->to_string();
                } else if (retained_uuid) {
                    project_render_settings
                        ["environment_reference_uuid"] =
                            retained_uuid->to_string();
                }
            } else if (retained_uuid) {
                project_render_settings
                    ["environment_reference_uuid"] =
                        retained_uuid->to_string();
            }
        }
        // Earlier readers require both panel cameras. GUIL retains every
        // independent view; these entries provide their two-panel fallback.
        const auto legacy_views = saved_screen.views();
        const auto* const primary = saved_screen.view(legacy_views.front());
        const auto* const secondary =
            saved_screen.view(legacy_views.size() > 1 ? legacy_views[1] : legacy_views.front());
        const Json legacy_cameras = Json::array({
            panelCameraProjectStateToJson(
                "primary", capturePanelCameraProjectState(primary->camera, primary->settings.ortho_scale)),
            panelCameraProjectStateToJson(
                "secondary", capturePanelCameraProjectState(secondary->camera, secondary->settings.ortho_scale)),
        });
        Json view_known{
            {"version", 1},
            // Opening a browser-authored camera resolves its long-axis FOV
            // against this viewport. Later saves keep the native vertical FOV.
            {"long_axis_fov_degrees", nullptr},
            {"render_settings",
             std::move(project_render_settings)},
            {"panel_cameras", legacy_cameras},
            {"navigation",
             {
                 {"mode",
                  InputController::
                      cameraNavigationModeName(
                          input_controller
                              ->cameraNavigationMode())},
                 {"view_snap",
                  input_controller
                      ->cameraViewSnapEnabled()},
                 {"up_axis", std::string(navigationUpAxisName(input_controller->navigationUpAxis()))},
             }},
            {"split",
             {
                 {"gt_camera_id",
                  rendering_manager
                              ->getCurrentCameraId() >=
                          0
                      ? Json(
                            rendering_manager
                                ->getCurrentCameraId())
                      : Json(nullptr)},
                 {"left_node_uuid", split_node_uuid_json(settings.split_view_left_node_id)},
                 {"right_node_uuid", split_node_uuid_json(settings.split_view_right_node_id)},
             }},
            {"camera_bookmarks",
             std::move(bookmarks_json)},
            {"tools",
             {
                 {"active_tool_id",
                  std::string(
                      tool_registry
                          .getActiveTool())},
                 {"selection_submode",
                  selection_submode_name(
                      gizmo
                          .getSelectionSubMode())},
                 {"active_submode_id",
                  std::string(
                      tool_registry
                          .getActiveSubmode())},
                 {"gizmo_operation",
                  gizmo_operation_name(
                      gizmo.getOperation())},
                 {"transform_space",
                  transform_space_name(
                      gizmo
                          .getTransformSpace())},
                 {"pivot_mode",
                  pivot_mode_name(
                      gizmo.getPivotMode())},
                 {"multi_transform_mode",
                  multi_transform_mode_name(
                      gizmo
                          .getMultiTransformMode())},
                 {"crop_shape",
                  gizmo.cropToolShape()},
                 {"crop_operation",
                  gizmo.cropToolOperation()},
                 {"selection",
                  selectionToolProjectStateToJson(SelectionToolProjectState{
                      .brush_radius = selection_tool ? selection_tool->getBrushRadius() : 20.0f,
                      .crop_filter = selection_tool && selection_tool->isCropFilterEnabled(),
                      .depth_filter = selection_tool && selection_tool->isDepthFilterEnabled(),
                      .depth_near = selection_tool ? selection_tool->getDepthNear() : 0.0f,
                      .depth_far = selection_tool ? selection_tool->getDepthFar() : kDefaultDepthFilterFar,
                      .depth_range_configured = selection_tool && selection_tool->isDepthRangeConfigured(),
                      .restrict_to_selected_nodes = !selection_tool || selection_tool->restrictToSelectedNodes(),
                  })},
             }},
            {"sequencer_view",
             {
                 {"show_camera_path",
                  sequencer_ui
                      .show_camera_path},
             }},
        };
        if (auto retained_view = chapter_root(result.view.dom(), "VIEW"); retained_view) {
            const auto unsupported = collectUnsupportedSessionSettings(
                Json::object(), *retained_view, Json::object());
            for (const auto& setting : unsupported) {
                if (setting.path == "panel_cameras[].panel") {
                    const auto index = setting.fallback == "primary" ? 0u : 1u;
                    view_known["panel_cameras"][index]["panel"] = setting.value;
                }
            }
        }
        if (auto merged =
                result.view.merge_known_state(
                    view_known);
            !merged) {
            return std::move(merged).error();
        }
        if (auto merged_bookmarks =
                result.view.dom().get_json(
                    "camera_bookmarks");
            merged_bookmarks &&
            merged_bookmarks->is_array()) {
            Json current_bookmarks = Json::array();
            for (auto& entry :
                 *merged_bookmarks) {
                if (!entry.is_object())
                    continue;
                const auto id = entry.value(
                    "id", std::string{});
                if (std::ranges::any_of(
                        bookmarks,
                        [&id](
                            const auto& bookmark) {
                            return bookmark.id == id;
                        })) {
                    current_bookmarks.push_back(
                        std::move(entry));
                }
            }
            if (auto set =
                    result.view.dom().set_json(
                        "camera_bookmarks",
                        std::move(
                            current_bookmarks));
                !set) {
                return std::move(set).error();
            }
        }

        const auto& controller =
            gui_manager->sequencer();
        Json timeline = Json::parse(
            controller.saveToJson().dump());
        Json clips = Json::array();
        const auto numbered_sequences = gui_manager->sequencerUI().numberedPlyClips();
        for (const auto* clip : numbered_sequences) {
            if (omit_filter.omits(clip->node_uuid))
                continue;
            const auto retained_clips =
                result.sequencer.dom()
                    .get_json("ply_sequences");
            Json frames = Json::array();
            for (const auto& frame :
                 clip->frames) {
                frames.push_back({
                    {"locator",
                     lfs::core::path_to_utf8(
                         frame.path.filename())},
                    {"node_name",
                     frame.node_name},
                    {"node_uuid",
                     frame.node_uuid
                         .to_string()},
                });
            }
            Json saved_clip{
                {"primary", clip == controller.plySequence()},
                {"node_name", clip->node_name},
                {"node_uuid",
                 clip->node_uuid.to_string()},
                {"directory_reference_uuid",
                 nullptr},
                {"directory_hint",
                 lfs::core::path_to_utf8(
                     clip->directory
                         .filename())},
                {"frames", std::move(frames)},
                {"fps", clip->fps},
            };
            std::optional<lfs::core::Uuid>
                retained_uuid;
            if (retained_clips &&
                retained_clips->is_array()) {
                const auto retained_clip =
                    std::ranges::find_if(
                        *retained_clips,
                        [&](const Json& item) {
                            return item.is_object() &&
                                   scalar<std::string>(item, "node_uuid") ==
                                       clip->node_uuid
                                           .to_string();
                        });
                if (retained_clip !=
                    retained_clips->end()) {
                    const auto reference =
                        retained_clip->find(
                            "directory_reference_uuid");
                    if (reference !=
                            retained_clip->end() &&
                        reference->is_string()) {
                        retained_uuid =
                            lfs::core::Uuid::
                                from_string(
                                    reference->get<
                                        std::string>());
                    }
                }
            }
            if (references &&
                !clip->directory.empty()) {
                const auto key = std::format(
                    "sequencer.ply_sequence.{}",
                    clip->node_uuid.to_string());
                auto minted =
                    lfs::io::project::
                        upsert_path_reference(
                            *references,
                            project_root,
                            clip->directory,
                            key,
                            "ply_sequence_directory",
                            retained_uuid);
                if (minted) {
                    saved_clip
                        ["directory_reference_uuid"] =
                            minted->to_string();
                    if (!project_root.empty()) {
                        std::error_code error;
                        const auto absolute =
                            std::filesystem::absolute(
                                clip->directory, error)
                                .lexically_normal();
                        const auto root =
                            std::filesystem::absolute(
                                project_root, error)
                                .lexically_normal();
                        if (!error) {
                            const auto relative =
                                absolute
                                    .lexically_relative(
                                        root);
                            const auto relative_text =
                                lfs::core::path_to_generic_utf8(relative);
                            const auto first = relative.begin();
                            if (!relative.empty() &&
                                relative != "." &&
                                (first == relative.end() ||
                                 *first != std::filesystem::path(".."))) {
                                saved_clip
                                    ["directory_hint"] =
                                        relative_text;
                            }
                        }
                    }
                } else if (retained_uuid) {
                    saved_clip
                        ["directory_reference_uuid"] =
                            retained_uuid->to_string();
                }
            } else if (retained_uuid) {
                saved_clip
                    ["directory_reference_uuid"] =
                        retained_uuid->to_string();
            }
            clips.push_back(std::move(saved_clip));
        }
        auto sequencer_preferences = fields_to_json(sequencer_ui, sequencer_preference_fields());
        sequencer_preferences["reconstruction"] = Json::parse(*reconstruction_json);
        if (const auto retained_selection = result.sequencer.dom().get_json("preferences.reconstruction")) {
            const auto parsed = lfs::io::video::deserializeVideoReconstructionSelection(retained_selection->dump());
            if (!parsed && parsed.error().issue ==
                               lfs::io::video::VideoReconstructionSelectionIssue::UnsupportedVersion) {
                // Do not merge a future schema's opaque members into version 1.
                // Same-version unknown members retain the normal SEQR preservation rules.
                if (auto removed = result.sequencer.dom().remove("preferences.reconstruction"); !removed)
                    return std::move(removed).error();
            }
        }
        const Json sequencer_known{
            {"version", 1},
            {"timeline", std::move(timeline)},
            {"ply_sequences", std::move(clips)},
            {"playhead", controller.playhead()},
            {"loop_mode",
             loop_mode_name(
                 controller.loopMode())},
            {"playback_speed",
             controller.playbackSpeed()},
            {"preferences", std::move(sequencer_preferences)},
            {"view",
             {
                 {"zoom",
                  gui_manager->sequencerUI()
                      .timelineZoom()},
                 {"pan",
                  gui_manager->sequencerUI()
                      .timelinePan()},
                 {"selected_keyframe_id",
                  controller.selectedKeyframeId()
                      ? Json(*controller
                                  .selectedKeyframeId())
                      : Json(nullptr)},
             }},
        };
        if (auto merged =
                result.sequencer
                    .merge_known_state(
                        sequencer_known);
            !merged) {
            return std::move(merged).error();
        }
        // Omission means removal for this live-owned optional field; retain
        // the other timeline members, including extensions from newer writers.
        if (!controller.timeline().revealClip()) {
            if (auto removed = result.sequencer.dom().remove("timeline.reveal_clip"); !removed)
                return std::move(removed).error();
        }
        if (controller.timeline().revealClip() && !controller.timeline().revealClip()->shader_id) {
            if (auto removed = result.sequencer.dom().remove("timeline.reveal_clip.shader_id"); !removed)
                return std::move(removed).error();
        }
        // The live timeline owns the key list. The additive merge preserves
        // extension fields on surviving keys, but must not retain removed tails.
        const auto keyframe_count = sequencer_known["timeline"]["keyframes"].size();
        if (const auto* merged_keys = result.sequencer.dom().get_json_ref("timeline.keyframes");
            merged_keys && merged_keys->is_array() && merged_keys->size() > keyframe_count) {
            Json current_keys(merged_keys->begin(), merged_keys->begin() + keyframe_count);
            if (auto set = result.sequencer.dom().set_json("timeline.keyframes", std::move(current_keys));
                !set) {
                return std::move(set).error();
            }
        }
        if (auto merged_clips =
                result.sequencer.dom()
                    .get_json(
                        "ply_sequences");
            merged_clips &&
            merged_clips->is_array()) {
            Json current_clips = Json::array();
            for (const auto* clip : numbered_sequences) {
                if (omit_filter.omits(clip->node_uuid))
                    continue;
                const auto uuid = clip->node_uuid.to_string();
                auto entry = std::ranges::find_if(*merged_clips, [&](const Json& item) {
                    return scalar<std::string>(item, "node_uuid") == uuid;
                });
                if (entry != merged_clips->end())
                    current_clips.push_back(std::move(*entry));
            }
            if (auto set =
                    result.sequencer.dom()
                        .set_json(
                            "ply_sequences",
                            std::move(
                                current_clips));
                !set) {
                return std::move(set).error();
            }
        }

        if (const auto* trainer_manager =
                viewer.getTrainerManager()) {
            result.metrics =
                trainer_manager
                    ->captureProjectMetrics();
        }
        if (const auto* scene_manager = viewer.getSceneManager()) {
            auto dom = lfs::io::JsonChapterDom::parse(
                scene_manager->modifierManager().toJson(true).dump(2));
            if (!dom)
                return std::move(dom).error();
            result.nodes = lfs::io::project::NodesSessionChapter(std::move(*dom));
        }

        preserveUnsupportedSessionSettings(result, retained);

        auto prepared =
            prepareGuiSessionRestore(result);
        if (!prepared)
            return std::move(prepared).error();
        return result;
    }

    namespace {

        editor::PythonEditorSessionState
        editor_state_from_json(
            const Json& file) {
            editor::PythonEditorSessionState state;
            assign_optional(
                file, "cursor_byte",
                state.cursor_byte);
            const auto anchor =
                file.find(
                    "selection_anchor_byte");
            if (anchor != file.end() &&
                !anchor->is_null() &&
                (anchor->is_number_integer() ||
                 anchor->is_number_unsigned())) {
                try {
                    state.selection_anchor_byte =
                        anchor->get<std::size_t>();
                } catch (
                    const nlohmann::json::exception&) {
                }
            }
            if (const auto scroll =
                    find_required_object(
                        file, "scroll");
                scroll != file.end()) {
                assign_optional(
                    *scroll, "x",
                    state.scroll_x);
                assign_optional(
                    *scroll, "y",
                    state.scroll_y);
            }
            if (const auto folds =
                    find_required_array(
                        file, "folds");
                folds != file.end()) {
                state.folds.reserve(folds->size());
                for (const auto& item : *folds) {
                    editor::
                        PythonEditorSessionFold fold;
                    if (!assign_optional(
                            item, "start_byte",
                            fold.start_byte) ||
                        !assign_optional(
                            item, "end_byte",
                            fold.end_byte) ||
                        !assign_optional(
                            item, "start_line",
                            fold.start_line) ||
                        !assign_optional(
                            item, "end_line",
                            fold.end_line)) {
                        continue;
                    }
                    assign_optional(
                        item, "kind", fold.kind);
                    assign_optional(
                        item, "collapsed",
                        fold.collapsed);
                    state.folds.push_back(
                        std::move(fold));
                }
            }
            return state;
        }

        struct CleanEditorFileRead {
            std::optional<std::string> text;
            std::string error;
            lfs::ErrorCode code = lfs::ErrorCode::NotFound;
        };

        CleanEditorFileRead read_clean_editor_file(
            const std::filesystem::path& path) {
            constexpr std::uintmax_t
                max_editor_file_bytes =
                    64U * 1024U * 1024U;
            std::error_code error;
            const auto size =
                lfs::core::native_fs::file_size(
                    path, error);
            if (error)
                return {.text = std::nullopt,
                        .error =
                            "Could not stat " +
                            lfs::core::path_to_utf8(path),
                        .code = lfs::ErrorCode::NotFound};
            if (size > max_editor_file_bytes)
                return {.text = std::nullopt,
                        .error =
                            "Editor file exceeds the 64 MiB restore limit: " +
                            lfs::core::path_to_utf8(path),
                        .code = lfs::ErrorCode::
                            ResourceExhausted};

            std::ifstream stream;
            if (!lfs::core::open_file_for_read(
                    path, std::ios::binary,
                    stream)) {
                return {.text = std::nullopt,
                        .error =
                            "Could not read editor file: " +
                            lfs::core::path_to_utf8(path),
                        .code = lfs::ErrorCode::NotFound};
            }
            std::string text(
                static_cast<std::size_t>(size),
                '\0');
            if (!text.empty()) {
                stream.read(
                    text.data(),
                    static_cast<std::streamsize>(
                        text.size()));
                if (!stream)
                    return {.text = std::nullopt,
                            .error =
                                "Could not read editor file: " +
                                lfs::core::path_to_utf8(path),
                            .code = lfs::ErrorCode::DataLoss};
            }
            return {.text = std::move(text),
                    .error = {},
                    .code = lfs::ErrorCode::NotFound};
        }

        void publish_editor_restore_error(
            const lfs::ErrorCode code,
            std::string detail) {
            lfs::ErrorBus::instance().publish(
                lfs::ErrorNotification{
                    .error = lfs::make_error(
                                 lfs::ErrorInit{
                                     .code = code,
                                     .domain = lfs::ErrorDomain::IO,
                                     .severity = lfs::Severity::Error,
                                     .retryability =
                                         lfs::Retryability::
                                             NotRetryable,
                                     .operation_id = {},
                                     .user_message =
                                         "Editor file not restored",
                                     .detail = std::move(detail),
                                     .detection =
                                         LFS_SOURCE_SITE_CURRENT(),
                                     .fields = {},
                                     .native = std::nullopt,
                                 })
                                 .with_context(
                                     gui::error_op::kOpenProject,
                                     LFS_SOURCE_SITE_CURRENT()),
                    .surface = lfs::ErrorSurface::Toast,
                    .actions = {},
                    .operation_id =
                        lfs::OperationId::generate(),
                });
        }

        std::optional<Json> panel_camera_json(
            const Json& root,
            const std::string_view panel) {
            const auto cameras =
                find_required_array(
                    root, "panel_cameras");
            if (cameras == root.end())
                return std::nullopt;
            const auto found =
                std::ranges::find_if(
                    *cameras,
                    [&](const Json& camera) {
                        const auto name =
                            scalar<std::string>(
                                camera, "panel");
                        return name &&
                               *name == panel;
                    });
            if (found != cameras->end())
                return std::optional<Json>{Json(*found)};
            return std::nullopt;
        }

        enum class GuilApply : std::uint8_t { Failed,
                                              Screen,
                                              Legacy };

        GuilApply apply_guil(
            VisualizerImpl& viewer,
            const Json& root) {
            auto* gui_manager =
                viewer.getGuiManager();
            if (!gui_manager)
                return GuilApply::Failed;

            const auto* screen_payload_ptr = find_space_payload(root, "screen");
            const Json screen_payload = screen_payload_ptr ? *screen_payload_ptr : Json::object();
            const auto* fixed_ptr = find_space_payload(root, "fixed_arrangement");
            const Json fixed = fixed_ptr ? *fixed_ptr : Json::object();
            const bool has_screen =
                screen_payload.contains("layout") &&
                screen_payload.contains("areas");
            if (has_screen) {
                auto loaded = screen::Screen::load(
                    screen_payload,
                    viewer.screens().editorTypes());
                if (!loaded)
                    return GuilApply::Failed;
                viewer.screens().replace(std::move(*loaded));
                if (const auto properties = find_required_object(screen_payload, "properties");
                    properties != screen_payload.end()) {
                    auto& editor = gui_manager->screenHost().properties();
                    if (const auto active_tab = scalar<std::string>(*properties, "active_tab"))
                        editor.setActiveTab(*active_tab);
                    if (const auto scroll = scalar<float>(*properties, "scroll"))
                        editor.setScroll(*scroll);
                }
            } else {
                viewer.screens().resetToDefault();
            }
            if (auto* rendering =
                    viewer.getRenderingManager())
                rendering->markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);

            LegacyLayoutState layout{.show_sequencer = gui_manager->isSequencerVisible()};
            if (!has_screen) {
                (void)read_fields(
                    fixed,
                    layout,
                    "GUIL.fixed_arrangement",
                    fixed_layout_fields());
            }

            const auto* registry_payload = find_space_payload(root, "panel_registry");
            const Json registry_empty = Json::object();
            const Json& registry = registry_payload ? *registry_payload : registry_empty;
            if (const auto active_tabs =
                    find_required_object(
                        registry, "active_tabs");
                active_tabs != registry.end()) {
                assign_optional(
                    *active_tabs, "main_panel",
                    layout.active_tab_id);
                const auto main_tabs = gui::PanelRegistry::instance()
                                           .get_panels_for_space(
                                               gui::PanelSpace::MainPanelTab);
                if (!layout.active_tab_id.empty() &&
                    std::ranges::none_of(main_tabs, [&](const auto& panel) {
                        return panel.id == layout.active_tab_id;
                    }))
                    layout.active_tab_id = main_tabs.empty() ? std::string{} : main_tabs.front().id;
            }
            const Json& chrome_root =
                has_screen ? screen_payload : fixed;
            if (const auto tree_json =
                    find_required_object(
                        chrome_root, "scene_tree");
                tree_json != chrome_root.end()) {
                gui::SceneTreeSessionChrome tree;
                if (const auto uuids =
                        find_required_array(
                            *tree_json,
                            "collapsed_uuids");
                    uuids != tree_json->end()) {
                    for (const auto& entry : *uuids) {
                        if (entry.is_string())
                            tree.collapsed_uuids.push_back(
                                entry.get<std::string>());
                    }
                }
                assign_optional(
                    *tree_json, "models_collapsed",
                    tree.models_collapsed);
                assign_optional(
                    *tree_json, "filter_text",
                    tree.filter_text);
                gui_manager->applySceneTreeChrome(tree);
            } else {
                gui_manager->resetSceneTreeChrome();
            }

            if (!has_screen) {
                if (const auto tab_strip =
                        scalar<float>(
                            fixed, "tab_strip_scroll")) {
                    gui_manager->setTabStripScroll(*tab_strip);
                } else {
                    gui_manager->setTabStripScroll(0.0f);
                }
            }

            if (!has_screen) {
                viewer.screens().edit([&](screen::Screen& screen) {
                    screen.setDockCollapsed(false, scalar<bool>(fixed, "left_dock_collapsed").value_or(false));
                    screen.setDockCollapsed(true, scalar<bool>(fixed, "right_dock_collapsed").value_or(false));
                });
                gui_manager->setSequencerVisible(layout.show_sequencer);
            }

            std::vector<gui::PanelProjectState>
                panels;
            if (const auto panel_array =
                    find_required_array(
                        registry, "panels");
                panel_array != registry.end()) {
                panels.reserve(
                    panel_array->size());
                for (const auto& saved :
                     *panel_array) {
                    const auto id =
                        scalar<std::string>(
                            saved, "id");
                    const auto space_name =
                        scalar<std::string>(
                            saved, "space");
                    const auto space =
                        space_name
                            ? panel_space_from_name(
                                  *space_name)
                            : std::nullopt;
                    if (!id)
                        continue;
                    gui::PanelProjectState state;
                    state.space = space.value_or(
                        gui::PanelRegistry::instance()
                            .default_space_for_panel(*id)
                            .value_or(gui::PanelSpace::Floating));
                    (void)read_fields(
                        saved,
                        state,
                        "GUIL.panel_registry.panels",
                        panel_fields());
                    panels.push_back(
                        std::move(state));
                }
            }
            gui::PanelRegistry::instance()
                .apply_project_state(panels);

            std::unordered_map<std::string, std::string>
                panel_payloads;
            if (const auto payloads =
                    find_required_object(
                        registry, "panel_payloads");
                payloads != registry.end()) {
                for (const auto& [id, value] :
                     payloads->items()) {
                    if (value.is_object())
                        panel_payloads.insert_or_assign(
                            id, value.dump());
                }
            }
            gui::PanelRegistry::instance()
                .apply_panel_payloads(panel_payloads);

            if (auto* window_states =
                    gui_manager
                        ->getWindowStates()) {
                bool console_visible =
                    window_states->contains(
                        "python_console") &&
                    window_states->at(
                        "python_console");
                if (!has_screen) {
                    assign_optional(
                        fixed,
                        "python_console_visible",
                        console_visible);
                    (*window_states)
                        ["python_console"] =
                            console_visible;
                }
                bool system_console_visible = false;
                assign_optional(
                    chrome_root,
                    "system_console_visible",
                    system_console_visible);
#ifdef WIN32
                gui::UIContext ctx{
                    .viewer = &viewer,
                    .window_states = window_states,
                    .editor = nullptr,
                    .sequencer_controller = nullptr,
                    .fonts = {}};
                gui::panels::SetSystemConsoleVisible(
                    ctx, system_console_visible);
#else
                (*window_states)["system_console"] =
                    system_console_visible;
#endif
            }

            const auto* console_payload = find_space_payload(root, "python_console");
            const Json console_empty = Json::object();
            const Json& console = console_payload ? *console_payload : console_empty;
            if (auto* console_state =
                    gui::panels::
                        PythonConsoleState::
                            tryGetInstance()) {
                int active_tab =
                    console_state
                        ->getActiveTab();
                float font_scale =
                    console_state
                        ->getFontScale();
                assign_optional(
                    console, "active_tab",
                    active_tab);
                assign_optional(
                    console, "font_scale",
                    font_scale);
                console_state->setActiveTab(
                    std::clamp(active_tab, 0, 2));
                console_state->setFontScale(
                    font_scale);
                if (const auto ratio =
                        scalar<float>(
                            console,
                            "splitter_ratio")) {
                    gui::panels::PythonConsoleState::
                        setSplitterRatio(*ratio);
                } else {
                    gui::panels::PythonConsoleState::
                        setSplitterRatio(0.6f);
                }
            } else if (const auto ratio =
                           scalar<float>(
                               console,
                               "splitter_ratio")) {
                gui::panels::PythonConsoleState::
                    setSplitterRatio(*ratio);
            } else {
                gui::panels::PythonConsoleState::
                    setSplitterRatio(0.6f);
            }
            return has_screen ? GuilApply::Screen : GuilApply::Legacy;
        }

        void shader_restore_warning(VisualizerImpl& viewer, const std::vector<std::string>& warnings) {
            if (warnings.empty())
                return;
            std::string details;
            for (const auto& warning : warnings) {
                LOG_WARN("Shader restore: {}", warning);
                if (details.size() < 2048)
                    details += warning + "\n";
            }
            if (auto* gui = viewer.getGuiManager())
                gui->enqueueToast({.title = LOC("editor.shader"),
                                   .message = LOCF("shader.restore_warning", details),
                                   .level = gui::ErrorNoticeLevel::Warning,
                                   .fingerprint = std::hash<std::string>{}("shader-restore")});
        }

        void apply_editor(
            VisualizerImpl& viewer,
            const Json& root) {
            (void)viewer;
            auto* console =
                gui::panels::PythonConsoleState::
                    tryGetInstance();
            if (!console)
                return;
            auto* python_editor =
                console->getEditor();
            if (!python_editor)
                return;

            const auto files =
                find_required_array(
                    root, "open_files");
            if (files == root.end())
                return;
            editor::
                PythonEditorWorkspaceSessionState
                    workspace;
            workspace.vim_mode =
                scalar<bool>(
                    root, "vim_mode")
                    .value_or(false);
            workspace.active_file =
                scalar<std::string>(
                    root, "active_file");
            workspace.open_files.reserve(
                files->size());
            for (const auto& file : *files) {
                const auto locator =
                    scalar<std::string>(
                        file, "locator");
                if (!locator)
                    continue;
                const bool shader = scalar<std::string>(file, "kind") == "shader";
                const bool modified = shader ? scalar<bool>(file, "file_modified").value_or(scalar<bool>(file, "modified").value_or(false)) : scalar<bool>(file, "modified").value_or(false);
                editor::EditorDocument document;
                if (shader) {
                    document.kind = editor::DocumentKind::Shader;
                    if (const auto id = scalar<std::string>(file, "shader_id"))
                        document.shader_asset = core::Uuid::from_string(*id);
                    if (const auto target = file.find("target"); target != file.end()) {
                        auto parsed = shaders::parseShaderTarget(nlohmann::json::parse(target->dump()));
                        if (parsed && viewer.getShaderService() && viewer.getShaderService()->validateTarget(*parsed))
                            document.target = *parsed;
                        else
                            shader_restore_warning(viewer, {"EDTR.target: invalid shader target"});
                    }
                }
                std::string text;
                if (shader) {
                    const auto assets = viewer.getShaderService() ? viewer.getShaderService()->assets() : std::vector<shaders::ShaderAsset>{};
                    const auto asset = std::ranges::find_if(assets, [&](const auto& a) { return document.shader_asset == a.id; });
                    if (asset != assets.end()) {
                        text = asset->source;
                        document.asset_revision = asset->revision;
                    } else if (document.shader_asset) {
                        document.shader_asset.reset();
                        shader_restore_warning(viewer, {"EDTR.shader_id: missing shader asset"});
                    }
                    text = scalar<std::string>(file, "embedded_buffer").value_or(text);
                } else if (modified) {
                    text = scalar<std::string>(
                               file,
                               "embedded_buffer")
                               .value_or(
                                   std::string{});
                } else if (
                    !locator->contains("://")) {
                    auto read =
                        read_clean_editor_file(
                            lfs::core::utf8_to_path(
                                *locator));
                    if (!read.text) {
                        publish_editor_restore_error(
                            read.code, read.error);
                        continue;
                    }
                    text = std::move(*read.text);
                }
                workspace.open_files.push_back(
                    editor::
                        PythonEditorSessionFile{
                            .locator =
                                *locator,
                            .text =
                                std::move(text),
                            .modified =
                                modified,
                            .editor =
                                editor_state_from_json(
                                    file),
                            .document = document,
                        });
            }
            if (workspace.active_file &&
                std::ranges::none_of(
                    workspace.open_files,
                    [&](const auto& file) {
                        return file.locator ==
                               *workspace
                                    .active_file;
                    })) {
                workspace.active_file.reset();
            }
            if (!workspace.active_file &&
                !workspace.open_files.empty()) {
                workspace.active_file =
                    workspace.open_files.front()
                        .locator;
            }

            python_editor
                ->restoreWorkspaceSessionState(
                    workspace);
            const auto active =
                workspace.active_file
                    ? std::ranges::find_if(
                          workspace.open_files,
                          [&](const auto& file) {
                              return file.locator ==
                                     *workspace
                                          .active_file;
                          })
                    : workspace.open_files.end();
            if (active ==
                workspace.open_files.end()) {
                console->setScriptPath({});
                console->setModified(false);
                return;
            }
            console->setScriptPath(
                active->locator.contains("://")
                    ? std::filesystem::path{}
                    : lfs::core::utf8_to_path(
                          active->locator));
            console->setModified(
                active->modified);
        }

        void apply_view(
            VisualizerImpl& viewer,
            const Json& root,
            std::vector<
                CameraBookmarkProjectState>&
                bookmarks,
            const std::optional<
                std::filesystem::path>&
                environment_map_path,
            const bool loaded_screen) {
            auto* rendering =
                viewer.getRenderingManager();
            auto* input =
                viewer.getInputController();
            auto* gui_manager =
                viewer.getGuiManager();
            if (!rendering || !input ||
                !gui_manager)
                return;

            const auto settings_json =
                find_required_object(
                    root, "render_settings");
            if (settings_json == root.end())
                return;
            auto restored =
                renderSettingsFromProjectJson(
                    *settings_json,
                    rendering->getSettings());
            if (!restored)
                return;
            auto* view3d = viewer.screens().view3D(viewer.screens().screen().activeView().value);
            if (const auto fov = scalar<float>(root, "long_axis_fov_degrees")) {
                const auto& viewport = view3d ? view3d->camera : viewer.getViewport();
                const auto aspect = std::max(1.0f, static_cast<float>(viewport.windowSize.x) /
                                                       std::max(1.0f, static_cast<float>(viewport.windowSize.y)));
                const float vertical = glm::degrees(2.0f * std::atan(std::tan(glm::radians(*fov) / 2.0f) / aspect));
                restored->focal_length_mm = lfs::rendering::vFovToFocalLength(vertical);
            }
            if (environment_map_path &&
                !environment_map_path->empty()) {
                restored->environment_map_path =
                    lfs::core::path_to_utf8(
                        *environment_map_path);
            }
            const auto resolve_split_node_uuid = [&](const char* key) -> std::optional<int32_t> {
                const auto split = find_required_object(root, "split");
                if (split == root.end()) {
                    return std::nullopt;
                }
                const auto uuid_str = scalar<std::string>(*split, key);
                if (!uuid_str || uuid_str->empty()) {
                    return std::nullopt;
                }
                const auto uuid = lfs::core::Uuid::from_string(*uuid_str);
                if (!uuid || uuid->is_nil()) {
                    return std::nullopt;
                }
                const auto id = viewer.getScene().getNodeIdByUuid(*uuid);
                if (id == core::NULL_NODE) {
                    return std::nullopt;
                }
                const auto* const node = viewer.getScene().getNodeById(id);
                if (!node || !isNodeComparable(viewer.getScene(), *node)) {
                    return std::nullopt;
                }
                return id;
            };
            restored->split_view_left_node_id = resolve_split_node_uuid("left_node_uuid");
            restored->split_view_right_node_id = resolve_split_node_uuid("right_node_uuid");
            if (restored->split_view_left_node_id &&
                restored->split_view_left_node_id == restored->split_view_right_node_id) {
                restored->split_view_right_node_id.reset();
            }
            // The split of two free cameras only exists while models are aligned.
            if (restored->split_view_mode == SplitViewMode::IndependentDual) {
                restored->split_view_mode = SplitViewMode::Disabled;
            }
            restored->gut =
                lfs::rendering::isGutBackend(
                    restored->raster_backend);
            if (!loaded_screen && view3d) {
                view3d->settings = restored->view();
                if (const auto primary_json =
                        panel_camera_json(root, "primary")) {
                    if (auto camera =
                            panelCameraProjectStateFromJson(*primary_json);
                        camera) {
                        applyPanelCameraProjectState(view3d->camera, view3d->settings, *camera);
                    }
                }
            }
            ViewSettings view_settings =
                view3d ? view3d->settings : restored->view();
            // Node ids are only valid in this session, so views are saved without them.
            view_settings.split_view_left_node_id = restored->split_view_left_node_id;
            view_settings.split_view_right_node_id = restored->split_view_right_node_id;
            rendering->restoreSettingsFromProject(
                RenderSettings(restored->scene(), view_settings),
                isProjectEnvironmentModeExplicit(*settings_json, restored->environment_mode));
            if (auto* selection_tool =
                    viewer.getSelectionTool()) {
                selection_tool
                    ->armPreserveRestoredRenderState();
            }

            if (const auto split =
                    find_required_object(
                        root, "split");
                split != root.end()) {
                const auto camera_id = scalar<int>(
                    *split, "gt_camera_id");
                rendering
                    ->setCurrentCameraId(
                        camera_id.value_or(-1));
            }

            if (const auto navigation =
                    find_required_object(
                        root, "navigation");
                navigation != root.end()) {
                const auto mode_name =
                    scalar<std::string>(
                        *navigation, "mode");
                const auto mode =
                    mode_name
                        ? InputController::
                              cameraNavigationModeFromName(
                                  *mode_name)
                        : std::nullopt;
                input->restoreProjectNavigation(
                    mode.value_or(
                        InputController::
                            CameraNavigationMode::
                                Orbit),
                    scalar<bool>(
                        *navigation,
                        "view_snap")
                        .value_or(false),
                    navigationUpAxisFromName(scalar<std::string>(*navigation, "up_axis").value_or("legacy_y")).value_or(NavigationUpAxis::LegacyY));
            }

            bookmarks.clear();
            if (const auto saved_bookmarks =
                    find_required_array(
                        root,
                        "camera_bookmarks");
                saved_bookmarks != root.end()) {
                bookmarks.reserve(
                    saved_bookmarks->size());
                for (const auto& saved :
                     *saved_bookmarks) {
                    const auto id =
                        scalar<std::string>(
                            saved, "id");
                    const auto name =
                        scalar<std::string>(
                            saved, "name");
                    auto camera =
                        panelCameraProjectStateFromJson(
                            saved);
                    if (id && name && camera) {
                        bookmarks.push_back({
                            .id = *id,
                            .name = *name,
                            .camera =
                                std::move(*camera),
                        });
                    }
                }
            }

            if (const auto sequencer_view =
                    find_required_object(
                        root, "sequencer_view");
                sequencer_view != root.end()) {
                assign_optional(
                    *sequencer_view,
                    "show_camera_path",
                    gui_manager
                        ->getSequencerUIState()
                        .show_camera_path);
            }
            rendering->markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
        }

        std::optional<ToolType> builtin_tool_type(
            const std::string_view id) {
            if (id == "builtin.select")
                return ToolType::Selection;
            if (id == "builtin.translate")
                return ToolType::Translate;
            if (id == "builtin.rotate")
                return ToolType::Rotate;
            if (id == "builtin.scale")
                return ToolType::Scale;
            if (id == "builtin.mirror")
                return ToolType::Mirror;
            if (id == "builtin.align")
                return ToolType::Align;
            return std::nullopt;
        }

        void deactivate_tool(VisualizerImpl& viewer) {
            lfs::core::events::tools::SetToolbarTool{
                .tool_mode = static_cast<int>(ToolType::None)}
                .emit();
            viewer.getEditorContext().setActiveTool(
                ToolType::None);
            viewer.getEditorContext().clearActiveOperator();
            UnifiedToolRegistry::instance()
                .clearActiveTool();
        }

        void apply_view_tools(
            VisualizerImpl& viewer,
            const Json& root) {
            auto* gui_manager =
                viewer.getGuiManager();
            auto* rendering =
                viewer.getRenderingManager();
            if (!gui_manager || !rendering) {
                deactivate_tool(viewer);
                return;
            }
            const bool sequencer_visible =
                gui_manager->isSequencerVisible();
            const auto finish = [&] {
                rendering
                    ->restoreDepthWindowStateFromProject();
                viewer.getEditorContext()
                    .armToolRestoreGuard();
                gui_manager->setSequencerVisible(sequencer_visible);
                rendering->markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
            };

            const auto tools =
                find_required_object(root, "tools");
            if (tools == root.end()) {
                deactivate_tool(viewer);
                finish();
                return;
            }

            auto& editor = viewer.getEditorContext();
            auto& registry = UnifiedToolRegistry::instance();
            const auto active_tool =
                scalar<std::string>(*tools,
                                    "active_tool_id")
                    .value_or(std::string{});

            if (active_tool == "builtin.cropbox" || active_tool == "builtin.crop" || active_tool == "builtin.roi") {
                const auto operation =
                    scalar<std::string>(*tools,
                                        "crop_operation")
                        .value_or("translate");
                const auto gizmo_type =
                    operation == "rotate" ? "rotate" : operation == "scale" ? "scale"
                                                                            : "translate";
                editor.setActiveOperator(active_tool, gizmo_type);
                registry.setActiveTool(active_tool);
                gui_manager->gizmo()
                    .setCropToolShape(
                        scalar<std::string>(
                            *tools, "crop_shape")
                            .value_or("box"));
                gui_manager->gizmo()
                    .setCropToolOperation(operation);
                if (!editor.hasSelection() ||
                    editor.isToolsDisabled() ||
                    !gui_manager->gizmo()
                         .ensureCropToolStateForRestore()) {
                    deactivate_tool(viewer);
                }
            } else if (const auto type =
                           builtin_tool_type(active_tool);
                       type && editor.isToolAvailable(*type)) {
                lfs::core::events::tools::SetToolbarTool{
                    .tool_mode = static_cast<int>(*type)}
                    .emit();
                if (editor.getActiveTool() != *type)
                    deactivate_tool(viewer);
            } else {
                deactivate_tool(viewer);
            }

            auto submode = scalar<std::string>(
                *tools, "selection_submode");
            if (!submode)
                submode = scalar<std::string>(
                    *tools, "active_submode_id");
            if (submode) {
                if (const auto parsed =
                        selection_submode_from_name(
                            *submode)) {
                    lfs::core::events::tools::SetSelectionSubMode{
                        .selection_mode =
                            static_cast<int>(*parsed)}
                        .emit();
                } else {
                    lfs::core::events::tools::SetSelectionSubMode{
                        .selection_mode =
                            static_cast<int>(SelectionSubMode::Centers)}
                        .emit();
                }
            }
            auto& gizmo = gui_manager->gizmo();
            const auto operation =
                scalar<std::string>(*tools,
                                    "gizmo_operation");
            gizmo.setOperation(
                operation && *operation == "rotate"
                    ? gui::GizmoOperation::Rotate
                : operation && *operation == "scale"
                    ? gui::GizmoOperation::Scale
                    : gui::GizmoOperation::Translate);
            gizmo.setTransformSpace(
                scalar<std::string>(*tools,
                                    "transform_space")
                            .value_or("local") == "world"
                    ? TransformSpace::World
                    : TransformSpace::Local);
            gizmo.setPivotMode(
                scalar<std::string>(*tools,
                                    "pivot_mode")
                            .value_or("origin") ==
                        "bounds_center"
                    ? PivotMode::BoundsCenter
                    : PivotMode::Origin);
            gizmo.setMultiTransformMode(
                scalar<std::string>(*tools,
                                    "multi_transform_mode")
                            .value_or("selection") ==
                        "individual"
                    ? gui::MultiTransformMode::Individual
                    : gui::MultiTransformMode::Selection);
            if (const auto shape =
                    scalar<std::string>(*tools,
                                        "crop_shape"))
                gizmo.setCropToolShape(*shape);
            if (const auto crop_operation =
                    scalar<std::string>(*tools,
                                        "crop_operation"))
                gizmo.setCropToolOperation(*crop_operation);

            if (auto* selection_tool =
                    viewer.getSelectionTool()) {
                if (const auto selection =
                        find_required_object(*tools,
                                             "selection");
                    selection != tools->end()) {
                    auto tool_state = selectionToolProjectStateFromJson(*selection);
                    selection_tool->restoreProjectPreferences(
                        tool_state.brush_radius,
                        tool_state.crop_filter,
                        tool_state.depth_filter,
                        tool_state.restrict_to_selected_nodes);
                    const auto render_json =
                        find_required_object(
                            root, "render_settings");
                    // The range is saved on its own and outlives a disabled filter.
                    // Always apply the parsed range so projects without saved range keys cannot
                    // inherit one from the project that was open before.
                    const bool has_depth_range =
                        scalar<float>(*selection, "depth_near").has_value() &&
                        scalar<float>(*selection, "depth_far").has_value();
                    selection_tool->restoreDepthFilterRange(
                        tool_state.depth_near, tool_state.depth_far,
                        tool_state.depth_range_configured);
                    if (render_json != root.end()) {
                        if (auto settings =
                                renderSettingsFromProjectJson(
                                    *render_json,
                                    rendering->getSettings())) {
                            // Projects from before the range was saved hold it only in an
                            // enabled box. Their disabled boxes are constructor defaults.
                            if (!has_depth_range && settings->depth_filter_enabled) {
                                selection_tool
                                    ->restoreDepthFilterBox(
                                        settings->depth_filter_min,
                                        settings->depth_filter_max);
                            }
                            tool_state.depth_near = selection_tool->getDepthNear();
                            tool_state.depth_far = selection_tool->getDepthFar();
                            rendering->updateSettings(restoreSelectionDepthFilterRenderSettings(
                                rendering->getSettings(), *settings, tool_state));
                        }
                    }
                }
            }
            finish();
        }

        void apply_sequencer(
            VisualizerImpl& viewer,
            const Json& root,
            const std::vector<std::optional<std::filesystem::path>>& resolved_directories) {
            auto* gui_manager =
                viewer.getGuiManager();
            if (!gui_manager)
                return;
            auto& controller =
                gui_manager->sequencer();
            controller.stop();
            controller.clearPlySequence();
            gui_manager->sequencerUI().resetNumberedPlyStreams();

            if (const auto timeline =
                    find_required_object(
                        root, "timeline");
                timeline != root.end()) {
                const auto standard_json =
                    nlohmann::json::parse(
                        timeline->dump());
                if (!controller.loadFromJson(standard_json))
                    shader_restore_warning(viewer, {"SEQR.timeline: timeline could not be restored"});
            }

            if (const auto clips = find_required_array(root, "ply_sequences"); clips != root.end()) {
                auto& manager = gui_manager->sequencerUI();
                for (size_t index = 0; index < clips->size(); ++index) {
                    const auto& item = (*clips)[index];
                    const auto frames = find_required_array(item, "frames");
                    if (frames == item.end() || frames->empty())
                        continue;
                    if (std::ranges::any_of(*frames, [](const Json& frame) {
                            const auto locator = scalar<std::string>(frame, "locator");
                            return !locator || !lfs::io::project::isPortablePlySequenceLocator(*locator);
                        })) {
                        shader_restore_warning(viewer, {"SEQR.ply_sequences.frames: skipped playback for a clip with a non-portable frame locator"});
                        continue;
                    }
                    const auto directory = index < resolved_directories.size() && resolved_directories[index]
                                               ? *resolved_directories[index]
                                               : lfs::core::utf8_to_path(scalar<std::string>(item, "directory_hint").value_or(std::string{}));
                    const float fps = item.value("fps", DEFAULT_SEQUENCE_FPS);
                    const auto name = scalar<std::string>(item, "node_name").value_or(std::string{});
                    const auto uuid = lfs::core::Uuid::from_string(scalar<std::string>(item, "node_uuid").value_or(std::string{})).value_or(lfs::core::Uuid{});
                    std::vector<std::filesystem::path> paths;
                    std::vector<std::string> names;
                    std::vector<lfs::core::Uuid> uuids;
                    paths.reserve(frames->size());
                    names.reserve(frames->size());
                    uuids.reserve(frames->size());
                    for (const auto& frame : *frames) {
                        paths.push_back(directory / lfs::core::utf8_to_path(frame.value("locator", std::string{})));
                        names.push_back(frame.value("node_name", std::string{}));
                        uuids.push_back(lfs::core::Uuid::from_string(frame.value("node_uuid", std::string{})).value_or(lfs::core::Uuid{}));
                    }
                    if (item.value("primary", index == 0)) {
                        controller.setPlySequence(directory, name, std::move(paths), std::move(names), fps, uuid, std::move(uuids));
                        manager.restorePrimaryPlyStream();
                    } else {
                        PlySequenceClip clip{.directory = directory, .node_name = name, .node_uuid = uuid, .fps = fps};
                        clip.frames.reserve(paths.size());
                        for (size_t frame = 0; frame < paths.size(); ++frame)
                            clip.frames.push_back({std::move(paths[frame]), std::move(names[frame]), uuids[frame]});
                        if (!manager.restoreAppendedPlyClip(std::move(clip)))
                            shader_restore_warning(viewer, {"SEQR.ply_sequences: appended PLY sequence could not be restored"});
                    }
                }
            }

            const auto loop =
                scalar<std::string>(
                    root, "loop_mode")
                    .value_or("once");
            controller.setLoopMode(
                loop == "loop"
                    ? LoopMode::LOOP
                : loop == "ping_pong"
                    ? LoopMode::PING_PONG
                    : LoopMode::ONCE);
            controller.setPlaybackSpeed(
                scalar<float>(
                    root, "playback_speed")
                    .value_or(1.0f));
            controller.seek(
                scalar<float>(
                    root, "playhead")
                    .value_or(0.0f));
            controller.stop();
            controller.seek(
                scalar<float>(
                    root, "playhead")
                    .value_or(0.0f));

            auto& ui =
                gui_manager
                    ->getSequencerUIState();
            ui.reconstruction = {};
            if (const auto preferences =
                    find_required_object(
                        root, "preferences");
                preferences != root.end()) {
                (void)read_fields(
                    *preferences,
                    ui,
                    "SEQR.preferences",
                    sequencer_preference_fields());
                if (const auto found = preferences->find("reconstruction"); found != preferences->end()) {
                    auto selection = lfs::io::video::deserializeVideoReconstructionSelection(found->dump());
                    if (selection) {
                        ui.reconstruction = std::move(*selection);
                    } else if (selection.error().issue ==
                               lfs::io::video::VideoReconstructionSelectionIssue::UnsupportedVersion) {
                        LOG_WARN("Unsupported project video reconstruction selection version; using native");
                        lfs::ErrorBus::instance().publish(gui::unsupportedVideoReconstructionVersionNotification());
                    }
                }
                // Older projects derived the camera framing from export size.
                // Preserve that image when introducing an independent camera ratio.
                if (!preferences->contains("camera_width") || !preferences->contains("camera_height") ||
                    ui.camera_width < 1 || ui.camera_width > 8192 || ui.camera_height < 1 || ui.camera_height > 8192) {
                    const int width = std::clamp(ui.outputWidth(), 1, 8192);
                    const int height = std::clamp(ui.outputHeight(), 1, 8192);
                    const int divisor = std::gcd(width, height);
                    ui.camera_width = width / divisor;
                    ui.camera_height = height / divisor;
                }
                const auto fps_integer = [&](const char* key) -> std::optional<int> {
                    const auto value = preferences->find(key);
                    if (value == preferences->end())
                        return std::nullopt;
                    if (value->is_number_unsigned()) {
                        const auto number = value->get<uint64_t>();
                        return std::in_range<int>(number) ? std::optional(static_cast<int>(number)) : std::nullopt;
                    }
                    if (!value->is_number_integer())
                        return std::nullopt;
                    const auto number = value->get<int64_t>();
                    return std::in_range<int>(number) ? std::optional(static_cast<int>(number)) : std::nullopt;
                };
                const auto legacy_fps = fps_integer("framerate");
                const auto numerator = fps_integer("framerate_numerator");
                const auto denominator = fps_integer("framerate_denominator");
                const auto valid_rate = [](const int n, const int d) {
                    return d > 0 && n >= d && int64_t{n} <= 1000LL * d;
                };
                ui.framerate = std::clamp(legacy_fps.value_or(30), 1, 1000);
                ui.framerate_denominator = 1;
                if (numerator && denominator && valid_rate(*numerator, *denominator)) {
                    const auto rounded = (int64_t{*numerator} + *denominator / 2) / *denominator;
                    // Old writers preserve unknown exact fields. A changed legacy
                    // value must win over the stale pair they leave behind.
                    if (!legacy_fps || *legacy_fps < 1 || *legacy_fps > 1000 || *legacy_fps == rounded) {
                        ui.framerate = *numerator;
                        ui.framerate_denominator = *denominator;
                    }
                } else if (!preferences->contains("framerate_numerator") && legacy_fps && denominator &&
                           valid_rate(*legacy_fps, *denominator)) {
                    // Earlier revisions stored the numerator in the legacy key.
                    ui.framerate = *legacy_fps;
                    ui.framerate_denominator = *denominator;
                }
                if (!preferences->contains("export_fit") || ui.export_fit < 0 || ui.export_fit > 2)
                    ui.export_fit = 0;
            }
            // Controller values are canonical over the UI mirrors.
            ui.playback_speed =
                controller.playbackSpeed();
            ui.sequence_fps =
                controller.plySequenceFps();
            if (auto* rendering =
                    viewer.getRenderingManager()) {
                ui.equirectangular =
                    rendering->getSettings()
                        .equirectangular;
            }
            if (const auto view =
                    find_required_object(
                        root, "view");
                view != root.end()) {
                float zoom = gui_manager
                                 ->sequencerUI()
                                 .timelineZoom();
                float pan = gui_manager
                                ->sequencerUI()
                                .timelinePan();
                assign_optional(*view, "zoom", zoom);
                assign_optional(*view, "pan", pan);
                gui_manager->sequencerUI()
                    .setTimelineView(zoom, pan);
                if (view->contains(
                        "selected_keyframe_id") &&
                    (*view)["selected_keyframe_id"]
                        .is_number_unsigned()) {
                    controller.selectKeyframeById(
                        (*view)["selected_keyframe_id"]
                            .get<std::uint64_t>());
                }
            }
            gui_manager->sequencerUI()
                .syncKeyframesToSceneGraph();
        }

    } // namespace

    void applyGuiSession(
        VisualizerImpl& viewer,
        const PreparedGuiSessionRestore& prepared,
        std::vector<CameraBookmarkProjectState>&
            bookmarks) {
        auto gui = chapter_root(
            prepared.chapters.gui_layout.dom(),
            "GUIL");
        auto editor = chapter_root(
            prepared.chapters.editor.dom(),
            "EDTR");
        auto view = chapter_root(
            prepared.chapters.view.dom(),
            "VIEW");
        auto sequencer = chapter_root(
            prepared.chapters.sequencer.dom(),
            "SEQR");
        // prepareGuiSessionRestore already proved all four roots. These guards
        // keep the event callback noexcept if memory corruption intervenes.
        if (!gui || !editor || !view || !sequencer)
            return;
        for (const auto& spec : session_value_specs()) {
            Json& root = spec.chapter == "GUIL"   ? *gui
                         : spec.chapter == "VIEW" ? *view
                                                  : *sequencer;
            if (auto* value = session_value_path(root, spec.chapter, spec.path);
                value && !spec.accepts(*value))
                *value = spec.fallback;
        }
        // Panel registration can finish before a newly-visible console has
        // rendered its first frame. Materialize the session owner now so
        // GUIL console settings and EDTR are never consumed by a null owner.
        (void)gui::panels::PythonConsoleState::getInstance();

        if (!prepared.unsupported_settings.empty()) {
            std::string values;
            for (const auto& setting : prepared.unsupported_settings) {
                if (!values.empty())
                    values += ", ";
                values += setting.field + "=" + setting.value;
            }
            LOG_WARN("Project contains settings from a newer version; fallbacks were used: {}", values);
            if (auto* gui_manager = viewer.getGuiManager()) {
                gui_manager->enqueueToast({
                    .title = LOC("project.session.newer_settings.title"),
                    .message = LOCF("project.session.newer_settings.message", values),
                    .level = gui::ErrorNoticeLevel::Warning,
                    .fingerprint = std::hash<std::string>{}("project-session-newer-settings"),
                });
            }
        }

        // VIEW (except tools), GUIL, EDTR, and SEQR apply at the panels-ready
        // boundary. Functional tool activation waits for hydration + SELM.
        const auto guil = apply_guil(viewer, *gui);
        if (guil == GuilApply::Failed)
            return;
        apply_view(
            viewer, *view, bookmarks,
            prepared.environment_map_path,
            guil == GuilApply::Screen);
        if (auto* service = viewer.getShaderService()) {
            std::optional<core::Uuid> reveal;
            auto& timeline = (*sequencer)["timeline"];
            if (timeline.contains("reveal_clip") && timeline["reveal_clip"].is_object()) {
                auto& clip = timeline["reveal_clip"];
                if (clip.contains("effect") && clip["effect"] == 12) {
                    if (const auto id = scalar<std::string>(clip, "shader_id"))
                        reveal = core::Uuid::from_string(*id);
                    const auto assets = prepared.chapters.shaders.dom().get_json("assets");
                    if (!reveal || std::ranges::none_of(*assets, [&](const auto& a) { return a["uuid"] == reveal->to_string(); })) {
                        timeline.erase("reveal_clip");
                        reveal.reset();
                        shader_restore_warning(viewer, {"SEQR.reveal_clip: missing shader asset; only this clip was skipped"});
                    }
                }
            }
            shader_restore_warning(viewer, service->restoreProject(prepared.chapters.shaders, reveal));
        }
        apply_sequencer(
            viewer, *sequencer,
            prepared.ply_sequence_directories);
        if (auto* scene_manager = viewer.getSceneManager()) {
            const auto bytes = prepared.chapters.nodes.to_bytes();
            try {
                const auto json = Json::parse(
                    reinterpret_cast<const char*>(bytes.data()),
                    reinterpret_cast<const char*>(bytes.data()) + bytes.size());
                if (const auto restored = scene_manager->modifierManager().restoreJson(json);
                    !restored) {
                    LOG_WARN("Could not restore NODE chapter: {}", restored.error().message);
                }
            } catch (const nlohmann::json::exception& error) {
                LOG_WARN("Could not parse NODE chapter: {}", error.what());
            }
        }
        apply_editor(viewer, *editor);
        if (auto* service = viewer.getShaderService()) {
            auto restored = service->captureProject(prepared.chapters.shaders);
            if (restored)
                service->clearDirtyIfUnchanged(restored->token);
            else
                shader_restore_warning(viewer, {std::string(restored.error().user_message())});
        }
        if (auto* trainer = viewer.getTrainerManager(); trainer && prepared.restore_metrics) {
            trainer->restoreProjectMetrics(
                prepared.chapters.metrics);
        }
        if (auto* rendering =
                viewer.getRenderingManager()) {
            rendering->markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
        }
    }

    void applyGuiSessionTools(
        VisualizerImpl& viewer,
        const PreparedGuiSessionRestore& prepared) {
        auto* gui_manager = viewer.getGuiManager();
        const bool sequencer_visible =
            gui_manager &&
            gui_manager->isSequencerVisible();
        auto view = chapter_root(
            prepared.chapters.view.dom(), "VIEW");
        if (!view) {
            deactivate_tool(viewer);
            if (gui_manager) {
                gui_manager->setSequencerVisible(sequencer_visible);
            }
            return;
        }
        apply_view_tools(viewer, *view);
    }

} // namespace lfs::vis::project
