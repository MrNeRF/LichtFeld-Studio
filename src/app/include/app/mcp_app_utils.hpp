/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mcp/mcp_protocol.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "visualizer/gui/utils/native_file_dialog.hpp"
#include "visualizer/post_work_utils.hpp"
#include "visualizer/visualizer.hpp"

#include "core/error.hpp"
#include "core/path_utils.hpp"
#include "core/scene.hpp"

#include <glm/vec3.hpp>

#include <chrono>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lfs::app {

    enum class SelectionMaskComparison { Native,
                                         Host };

    inline int64_t changed_selection_count(const std::shared_ptr<core::Tensor>& before,
                                           const std::shared_ptr<core::Tensor>& after,
                                           const SelectionMaskComparison comparison,
                                           const std::optional<int64_t> before_count = std::nullopt,
                                           const std::optional<int64_t> after_count = std::nullopt) {
        if (before == after)
            return 0;

        const bool has_before = before && before->is_valid();
        const bool has_after = after && after->is_valid();
        const bool comparable = has_before && has_after && before->numel() == after->numel();
        if (comparison == SelectionMaskComparison::Host) {
            if (!comparable) {
                if (!has_before && !has_after)
                    return 0;
                const auto count = has_after ? after_count : before_count;
                if (count)
                    return *count;
                const auto& mask = has_after ? *after : *before;
                return static_cast<int64_t>((mask.device() == core::Device::CPU ? mask : mask.to_pageable_host()).count_nonzero());
            }

            // Group IDs matter even when the total selected count did not change.
            const auto prior = before->device() == core::Device::CPU ? before->contiguous() : before->to_pageable_host();
            const auto current = after->device() == core::Device::CPU ? after->contiguous() : after->to_pageable_host();
            if (prior.dtype() != core::DataType::UInt8 || current.dtype() != core::DataType::UInt8)
                return static_cast<int64_t>(current.ne(prior).count_nonzero());

            const auto* old_ids = prior.ptr<uint8_t>();
            const auto* new_ids = current.ptr<uint8_t>();
            int64_t changed = 0;
            for (std::size_t row = 0; row < current.numel(); ++row)
                changed += old_ids[row] != new_ids[row];
            return changed;
        }
        if (comparable) {
            const auto prior = before->device() == after->device() ? *before : before->to(after->device());
            return static_cast<int64_t>(after->ne(prior).count_nonzero());
        }
        if (has_after)
            return static_cast<int64_t>(after->count_nonzero());
        return has_before ? static_cast<int64_t>(before->count_nonzero()) : 0;
    }

    class SceneNodeCounts {
    public:
        explicit SceneNodeCounts(const core::Scene& scene) : scene_(scene) {}

        // One live-count snapshot per MCP response, shared across its nodes.
        // Physical row counts remain unchanged for selection offsets and topology.
        size_t get(const core::SceneNode& node) {
            if (node.type == core::NodeType::SPLAT) {
                if (!active_counts_) {
                    active_counts_ = scene_.getActiveGaussianCountsByNode();
                }
                if (const auto it = active_counts_->find(node.id); it != active_counts_->end()) {
                    return it->second;
                }
            }
            if (node.type == core::NodeType::CAMERA_GROUP) {
                // Restore stores 0. The scene tree counts camera children.
                return scene_.getCameraTrainingCounts(node.id).total;
            }
            return node.gaussian_count.load(std::memory_order_acquire);
        }

    private:
        const core::Scene& scene_;
        std::optional<std::unordered_map<core::NodeId, size_t>> active_counts_;
    };

    namespace detail {

        template <typename T>
        struct dependent_false : std::false_type {};

        template <typename T>
        struct is_string_expected : std::false_type {};

        template <typename T>
        struct is_string_expected<std::expected<T, std::string>> : std::true_type {};

        template <typename T>
        struct is_lfs_result : std::false_type {};

        template <typename T>
        struct is_lfs_result<lfs::Result<T>> : std::true_type {};

    } // namespace detail

    template <typename R>
    R make_post_failure(const std::string& error,
                        const lfs::ErrorCode code = lfs::ErrorCode::Unavailable,
                        std::string error_detail = "The GUI work queue rejected the MCP request") {
        if constexpr (std::is_same_v<R, nlohmann::json>) {
            return nlohmann::json{{"error", error}};
        } else if constexpr (detail::is_string_expected<R>::value) {
            return std::unexpected(error);
        } else if constexpr (detail::is_lfs_result<R>::value) {
            auto typed_error = lfs::make_error(
                lfs::ErrorInit{
                    .code = code,
                    .domain = lfs::ErrorDomain::MCP,
                    .severity = lfs::Severity::Error,
                    .retryability =
                        lfs::Retryability::NotRetryable,
                    .operation_id = {},
                    .user_message = error,
                    .detail = std::move(error_detail),
                    .detection =
                        LFS_SOURCE_SITE_CURRENT(),
                    .fields = {},
                    .native = std::nullopt,
                });
            if constexpr (
                std::same_as<
                    typename R::value_type, void>) {
                return R::failure(
                    std::move(typed_error));
            } else {
                return R(std::move(typed_error));
            }
        } else {
            static_assert(detail::dependent_false<R>::value, "Unsupported post_and_wait return type");
        }
    }

    inline constexpr std::string_view NATIVE_DIALOG_BLOCKED_ERROR =
        "The request needs a native file dialog, which cannot be answered over MCP; "
        "use a tool that takes an explicit path instead (for example project_save_as, "
        "project_open, scene_load_ply or scene_load_dataset)";

    namespace detail {

        // MCP work runs on the GUI thread, where a native modal dialog would block every
        // later request with no client able to answer it. Dialogs requested during the work
        // return at once, and the request fails instead of reporting a silent cancel.
        template <typename F>
        auto invoke_without_native_dialogs(F& fn) {
            using R = std::invoke_result_t<F&>;
            const vis::gui::ScopedNativeFileDialogBlock block;
            if constexpr (std::is_void_v<R>) {
                std::invoke(fn);
            } else {
                R result = std::invoke(fn);
                if constexpr (std::is_same_v<R, nlohmann::json> || is_string_expected<R>::value ||
                              is_lfs_result<R>::value) {
                    if (block.suppressedDialog())
                        return make_post_failure<R>(std::string(NATIVE_DIALOG_BLOCKED_ERROR),
                                                    lfs::ErrorCode::FailedPrecondition,
                                                    "A native file dialog was suppressed during MCP work");
                }
                return result;
            }
        }

        template <typename F, typename PostFn>
        auto post_and_wait_impl(PostFn&& post_fn, F&& fn) {
            using R = std::invoke_result_t<F>;
            constexpr const char* shutdown_error = "Viewer is shutting down";
            return vis::post_work_and_wait(
                std::forward<PostFn>(post_fn),
                [fn = std::forward<F>(fn)]() mutable { return invoke_without_native_dialogs(fn); },
                [] { return make_post_failure<R>(shutdown_error); });
        }

    } // namespace detail

    template <typename F>
    auto post_and_wait(vis::Visualizer* viewer, F&& fn) {
        using R = std::invoke_result_t<F>;

        if (viewer->isOnViewerThread()) {
            if (!viewer->acceptsPostedWork())
                return make_post_failure<R>("Viewer is shutting down");
            return detail::invoke_without_native_dialogs(fn);
        }

        return detail::post_and_wait_impl(
            [viewer](vis::Visualizer::WorkItem work) { return viewer->postWork(std::move(work)); },
            std::forward<F>(fn));
    }

    inline lfs::Result<vis::ProjectInfo>
    wait_for_project_generation(
        vis::Visualizer* viewer,
        const std::uint64_t previous_generation,
        const std::filesystem::path& expected_path,
        const bool require_newer_generation) {
        constexpr auto TIMEOUT =
            std::chrono::minutes(2);
        constexpr auto POLL_INTERVAL =
            std::chrono::milliseconds(25);
        const auto deadline =
            std::chrono::steady_clock::now() +
            TIMEOUT;
        std::uint64_t last_generation =
            previous_generation;
        do {
            auto poll = post_and_wait(
                viewer, [viewer] {
                    return viewer->projectPollWrite();
                });
            if (!poll) {
                return std::move(poll).error();
            }
            last_generation = poll->generation;
            if (!poll->running) {
                break;
            }
            std::this_thread::sleep_for(
                POLL_INTERVAL);
        } while (
            std::chrono::steady_clock::now() <
            deadline);
        auto latest = post_and_wait(
            viewer, [viewer] {
                return viewer->projectGetInfo();
            });
        if (!latest) {
            return std::move(latest).error();
        }
        last_generation = latest->generation;
        if (!latest->project_write_running &&
            !latest->project_write_error.empty()) {
            return lfs::make_error(
                lfs::ErrorInit{
                    .code = latest->project_write_error_code.value_or(
                        lfs::ErrorCode::Unavailable),
                    .domain = lfs::ErrorDomain::MCP,
                    .severity = lfs::Severity::Error,
                    .retryability = lfs::Retryability::NotRetryable,
                    .operation_id = {},
                    .user_message = "The project save failed.",
                    .detail = latest->project_write_error,
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                    .fields = {},
                    .native = std::nullopt});
        }
        if (latest->path &&
            latest->path->lexically_normal() ==
                expected_path.lexically_normal() &&
            (!require_newer_generation ||
             latest->generation >
                 previous_generation)) {
            return latest;
        }
        return lfs::make_error(
            lfs::ErrorInit{
                .code =
                    lfs::ErrorCode::
                        DeadlineExceeded,
                .domain =
                    lfs::ErrorDomain::MCP,
                .severity =
                    lfs::Severity::Error,
                .retryability =
                    lfs::Retryability::
                        RetryableWithBackoff,
                .operation_id = {},
                .user_message =
                    "The project save did not publish before the MCP deadline.",
                .detail = std::format(
                    "Timed out waiting for the explicit .licht generation at '{}' (last generation {})",
                    core::path_to_utf8(
                        expected_path),
                    last_generation),
                .detection =
                    LFS_SOURCE_SITE_CURRENT(),
                .fields =
                    lfs::SmallFields{}
                        .add(
                            "path",
                            core::path_to_utf8(
                                expected_path))
                        .add(
                            "last_generation",
                            last_generation),
                .native = std::nullopt,
            });
    }

    inline lfs::Result<vis::ProjectInfo>
    wait_for_project_write(
        vis::Visualizer* viewer,
        const std::string_view operation) {
        constexpr auto TIMEOUT =
            std::chrono::minutes(2);
        constexpr auto POLL_INTERVAL =
            std::chrono::milliseconds(25);
        const auto deadline =
            std::chrono::steady_clock::now() +
            TIMEOUT;
        do {
            auto poll = post_and_wait(
                viewer, [viewer] {
                    return viewer->projectPollWrite();
                });
            if (!poll) {
                return std::move(poll).error();
            }
            if (!poll->running) {
                break;
            }
            std::this_thread::sleep_for(
                POLL_INTERVAL);
        } while (
            std::chrono::steady_clock::now() <
            deadline);
        auto latest = post_and_wait(
            viewer, [viewer] {
                return viewer->projectGetInfo();
            });
        if (!latest) {
            return std::move(latest).error();
        }
        if (!latest->project_write_running) {
            if (!latest->project_write_error.empty()) {
                return lfs::make_error(
                    lfs::ErrorInit{
                        .code = latest
                                    ->project_write_error_code
                                    .value_or(
                                        lfs::ErrorCode::Unavailable),
                        .domain =
                            lfs::ErrorDomain::
                                MCP,
                        .severity =
                            lfs::Severity::
                                Error,
                        .retryability =
                            lfs::Retryability::
                                NotRetryable,
                        .operation_id = {},
                        .user_message =
                            std::format(
                                "{} failed.",
                                operation),
                        .detail =
                            latest
                                ->project_write_error,
                        .detection =
                            LFS_SOURCE_SITE_CURRENT(),
                        .fields = {},
                        .native =
                            std::nullopt,
                    });
            }
            return latest;
        }
        return lfs::make_error(
            lfs::ErrorInit{
                .code =
                    lfs::ErrorCode::
                        DeadlineExceeded,
                .domain =
                    lfs::ErrorDomain::MCP,
                .severity =
                    lfs::Severity::Error,
                .retryability =
                    lfs::Retryability::
                        RetryableWithBackoff,
                .operation_id = {},
                .user_message =
                    std::format(
                        "{} did not finish before the MCP deadline.",
                        operation),
                .detail =
                    "Timed out waiting for the shared project-write job",
                .detection =
                    LFS_SOURCE_SITE_CURRENT(),
                .fields = {},
                .native = std::nullopt,
            });
    }

    inline std::expected<std::vector<mcp::McpResourceContent>, std::string> single_json_resource(
        const std::string& uri,
        nlohmann::json payload) {
        return std::vector<mcp::McpResourceContent>{
            mcp::McpResourceContent{
                .uri = uri,
                .mime_type = "application/json",
                .content = payload.dump(2)}};
    }

    inline std::expected<std::vector<mcp::McpResourceContent>, std::string> single_blob_resource(
        const std::string& uri,
        const std::string& mime_type,
        std::string base64_payload) {
        return std::vector<mcp::McpResourceContent>{
            mcp::McpResourceContent{
                .uri = uri,
                .mime_type = mime_type,
                .content = std::move(base64_payload)}};
    }

    // Schema for a fixed-length list of numbers such as an [x,y,z] vector. ToolRegistry
    // rejects a wrong length or a non-number element before the handler runs.
    [[nodiscard]] inline nlohmann::json number_array_schema(const int size, std::string description) {
        return nlohmann::json{{"type", "array"},
                              {"items", nlohmann::json{{"type", "number"}}},
                              {"minItems", size},
                              {"maxItems", size},
                              {"description", std::move(description)}};
    }

    // Schema for a screen-space point list [[x0,y0], [x1,y1], ...] of at least min_points points.
    [[nodiscard]] inline nlohmann::json point_list_schema(const int min_points, std::string description) {
        auto point = number_array_schema(2, "Screen point [x,y]");
        point.erase("description");
        return nlohmann::json{{"type", "array"},
                              {"items", std::move(point)},
                              {"minItems", min_points},
                              {"description", std::move(description)}};
    }

    // Why the viewer's set_view would silently ignore this view (eye and target that
    // coincide, or coordinates too large to form a view direction in float), or nullopt.
    [[nodiscard]] inline std::optional<std::string> view_vectors_error(const glm::vec3& eye,
                                                                       const glm::vec3& target,
                                                                       const glm::vec3& up) {
        if (lfs::rendering::tryMakeVisualizerLookAtRotation(eye, target, up))
            return std::nullopt;
        return std::format(
            "Fields 'eye' [{}, {}, {}], 'target' [{}, {}, {}] and 'up' [{}, {}, {}] describe no camera view; "
            "eye and target must differ and stay small enough to form a view direction in float",
            eye.x, eye.y, eye.z, target.x, target.y, target.z, up.x, up.y, up.z);
    }

    // Selection tools: an omitted camera_index means "the current viewer".
    // A value >= 0 names a dataset camera; out-of-range values fail in the service.
    inline constexpr int SELECTION_VIEWER_CAMERA_INDEX = -1;

    [[nodiscard]] inline int selection_camera_index_from_args(const nlohmann::json& args) {
        return args.value("camera_index", SELECTION_VIEWER_CAMERA_INDEX);
    }

} // namespace lfs::app
