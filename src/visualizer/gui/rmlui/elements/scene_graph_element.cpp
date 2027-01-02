/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/rmlui/elements/scene_graph_element.hpp"
#include "core/camera_views.hpp"
#include "core/error.hpp"
#include "core/native_fs.hpp"
#include "gui/camera_thumbnail_policy.hpp"
#include "gui/rmlui/elements/scene_graph_drop_target.hpp"
#include "gui/scene_graph_context_actions.hpp"
#include "gui/scene_tree_session.hpp"
#include "operator/ops/model_alignment_ops.hpp"

#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/logger.hpp"
#include "core/number_format.hpp"
#include "core/path_utils.hpp"
#include "core/provenance.hpp"
#include "core/skybox_shell.hpp"
#include "core/splat_data_transform.hpp"
#include "core/tensor.hpp"
#include "gui/async_task_manager.hpp"
#include "gui/global_context_menu.hpp"
#include "gui/gui_focus_state.hpp"
#include "gui/gui_manager.hpp"
#include "gui/panel_registry.hpp"
#include "gui/string_keys.hpp"
#include "gui/utils/file_transfer_progress.hpp"
#include "gui/utils/native_drag_scheduler.hpp"
#include "gui/utils/native_file_dialog.hpp"
#include "gui/utils/native_file_drag.hpp"
#include "gui/utils/splat_drag_selection.hpp"
#include "gui/utils/splat_export_request.hpp"
#include "gui/utils/splat_transfer.hpp"
#include "io/exporter.hpp"
#include "io/formats/colmap.hpp"
#include "operator/operator_registry.hpp"
#include "preferences.hpp"
#include "python/python_runtime.hpp"
#include "rendering/rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "sequencer/sequencer_controller.hpp"
#include "training/training_manager.hpp"
#include "visualizer/core/editor_context.hpp"
#include "visualizer/core/parameter_manager.hpp"
#include "visualizer/core/services.hpp"
#include "visualizer/gui_capabilities.hpp"
#include "visualizer_impl.hpp"
#include "window/window_manager.hpp"
#include <SDL3/SDL.h>

#include <RmlUi/Core.h>
#include <RmlUi/Core/Context.h>
#include <RmlUi/Core/Elements/ElementFormControlInput.h>
#include <RmlUi/Core/Event.h>
#include <RmlUi/Core/Input.h>
#include <SDL3/SDL_keyboard.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <charconv>
#include <cmath>
#include <deque>
#include <filesystem>
#include <format>
#include <functional>
#include <glm/mat4x4.hpp>
#include <optional>
#include <ranges>
#include <shared_mutex>
#include <sstream>

namespace lfs::vis::gui {

    using namespace lfs::core::events;
    namespace string_keys = lichtfeld::Strings;

    namespace {

        constexpr std::string_view kContextActionPrefix = "scene_panel:";

        [[nodiscard]] std::string tr(const char* key) {
            const std::string value = LOC(key);
            return value.empty() ? std::string(key) : value;
        }

        [[nodiscard]] std::string formatSplatLabel(const std::string& name, const size_t count) {
            if (count > 0)
                return std::format("{}  ({})", name, lfs::core::format_count(count));
            return name;
        }

        [[nodiscard]] std::string formatCameraGroupLabel(
            const std::string& name,
            const core::Scene::CameraTrainingCounts counts) {
            if (counts.total_views > counts.total) {
                if (counts.enabled == counts.total) {
                    return std::format("{}  ({} views \u00b7 {} frames)",
                                       name,
                                       lfs::core::format_count(counts.total_views),
                                       lfs::core::format_count(counts.total));
                }
                return std::format("{}  ({} / {} views \u00b7 {} / {} frames)",
                                   name,
                                   lfs::core::format_count(counts.enabled_views),
                                   lfs::core::format_count(counts.total_views),
                                   lfs::core::format_count(counts.enabled),
                                   lfs::core::format_count(counts.total));
            }
            if (counts.enabled == counts.total)
                return std::format("{}  ({})", name, lfs::core::format_count(counts.total));
            return std::format("{}  ({} / {})",
                               name,
                               lfs::core::format_count(counts.enabled),
                               lfs::core::format_count(counts.total));
        }

        constexpr int kMaxVirtualCameraViewsPerNode = 16;

        [[nodiscard]] core::NodeId makeVirtualCameraViewId(const core::NodeId parent_id, const int view_index) {
            return -2 - (parent_id * kMaxVirtualCameraViewsPerNode + view_index);
        }

        struct CameraViewLabelLensSignature {
            core::CameraModelType model = core::CameraModelType::PINHOLE;
            int width = 0;
            int height = 0;
            float fx = 0.0f;
            float fy = 0.0f;
            float cx = 0.0f;
            float cy = 0.0f;
            std::vector<float> radial;
            std::vector<float> tangential;
            bool operator==(const CameraViewLabelLensSignature&) const = default;
        };

        [[nodiscard]] const std::vector<std::string>& cachedCameraViewLabels(
            const core::Camera& cam,
            std::vector<std::pair<CameraViewLabelLensSignature, std::vector<std::string>>>& cache) {
            static const std::vector<std::string> kEmpty;
            const auto model = cam.camera_model_type();
            if (model != core::CameraModelType::EQUIRECTANGULAR &&
                model != core::CameraModelType::FISHEYE &&
                model != core::CameraModelType::THIN_PRISM_FISHEYE) {
                return kEmpty;
            }
            auto copy_vec = [](const core::Tensor& t) {
                if (!t.is_valid() || t.numel() == 0)
                    return std::vector<float>{};
                const auto host = t.cpu().contiguous();
                return std::vector<float>(host.ptr<float>(), host.ptr<float>() + host.numel());
            };
            CameraViewLabelLensSignature sig{};
            if (cam.is_undistort_precomputed()) {
                const auto& p = cam.undistort_params();
                sig.model = p.model_type;
                sig.width = p.src_width;
                sig.height = p.src_height;
                sig.fx = p.src_fx;
                sig.fy = p.src_fy;
                sig.cx = p.src_cx;
                sig.cy = p.src_cy;
                sig.radial.assign(p.distortion, p.distortion + std::clamp(p.num_distortion, 0, 12));
            } else {
                sig.model = model;
                sig.width = cam.camera_width();
                sig.height = cam.camera_height();
                sig.fx = cam.focal_x();
                sig.fy = cam.focal_y();
                sig.cx = cam.center_x();
                sig.cy = cam.center_y();
                sig.radial = copy_vec(cam.radial_distortion());
                sig.tangential = copy_vec(cam.tangential_distortion());
            }
            for (const auto& [cached_sig, labels] : cache) {
                if (cached_sig == sig)
                    return labels;
            }
            std::vector<std::string> labels;
            const auto plan = core::plan_camera_views_default(cam);
            if (plan.size() > 1) {
                labels.reserve(plan.size());
                for (const auto& view : plan) {
                    labels.push_back(core::camera_view_display_label(view.suffix));
                }
            }
            cache.emplace_back(std::move(sig), std::move(labels));
            return cache.back().second;
        }

        [[nodiscard]] std::string lowerCopy(std::string value) {
            std::ranges::transform(value, value.begin(), [](const unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return value;
        }

        [[nodiscard]] std::string encode(const std::string& value) {
            return Rml::StringUtilities::EncodeRml(value);
        }

        [[nodiscard]] std::string formatDp(const int value) {
            return std::to_string(value) + "dp";
        }

        [[nodiscard]] int colorChannel(const float value) {
            return std::clamp(static_cast<int>(std::round(value * 255.0f)), 0, 255);
        }

        [[nodiscard]] std::string formatCameraLossIconColor(const std::array<float, 3>& color) {
            constexpr float alpha = 1.0f;
            return std::format("rgba({}, {}, {}, {})",
                               colorChannel(color[0]),
                               colorChannel(color[1]),
                               colorChannel(color[2]),
                               colorChannel(alpha));
        }

        [[nodiscard]] bool colmapSparseDataExists(const std::filesystem::path& output_path) {
            constexpr std::array<std::string_view, 6> file_names{
                "cameras.bin",
                "images.bin",
                "points3D.bin",
                "cameras.txt",
                "images.txt",
                "points3D.txt",
            };
            for (const std::string_view file_name : file_names) {
                std::error_code ec;
                if (lfs::core::native_fs::exists(output_path / std::string(file_name), ec)) {
                    return true;
                }
            }
            return false;
        }

        [[nodiscard]] float currentDpRatio(const Rml::Element* element) {
            const Rml::Context* context = element ? element->GetContext() : nullptr;
            return context ? std::max(context->GetDensityIndependentPixelRatio(), 0.01f) : 1.0f;
        }

        [[nodiscard]] std::string cacheAttrName(std::string_view kind, std::string_view name) {
            return std::format("data-lfs-tree-{}-{}", kind, name);
        }

        bool setCachedInnerRml(Rml::Element* el, const std::string& value) {
            if (!el)
                return false;

            const std::string attr_name = cacheAttrName("rml", "value");
            if (el->GetAttribute<Rml::String>(attr_name.c_str(), "") == value)
                return false;

            el->SetInnerRML(value);
            el->SetAttribute(attr_name, value);
            return true;
        }

        bool setCachedProperty(Rml::Element* el, std::string_view name, const std::string& value) {
            if (!el)
                return false;

            const std::string attr_name = cacheAttrName("prop", name);
            if (el->GetAttribute<Rml::String>(attr_name.c_str(), "") == value)
                return false;

            el->SetProperty(std::string(name), value);
            el->SetAttribute(attr_name, value);
            return true;
        }

        bool setCachedOptionalProperty(Rml::Element* el,
                                       std::string_view name,
                                       const std::optional<std::string>& value) {
            if (!el)
                return false;

            const std::string attr_name = cacheAttrName("prop", name);
            const std::string encoded_value = value.value_or(std::string{});
            if (el->GetAttribute<Rml::String>(attr_name.c_str(), "") == encoded_value)
                return false;

            if (value)
                el->SetProperty(std::string(name), *value);
            else
                el->RemoveProperty(std::string(name));
            el->SetAttribute(attr_name, encoded_value);
            return true;
        }

        bool setCachedAttribute(Rml::Element* el, std::string_view name, const std::string& value) {
            if (!el)
                return false;

            const std::string attr_name = cacheAttrName("attr", name);
            if (el->GetAttribute<Rml::String>(attr_name.c_str(), "") == value)
                return false;

            el->SetAttribute(std::string(name), value);
            el->SetAttribute(attr_name, value);
            return true;
        }

        bool setCachedClass(Rml::Element* el, std::string_view name, const bool enabled) {
            if (!el)
                return false;

            const std::string attr_name = cacheAttrName("class", name);
            const char* const encoded = enabled ? "1" : "0";
            if (el->GetAttribute<Rml::String>(attr_name.c_str(), "") == encoded)
                return false;

            el->SetClass(std::string(name), enabled);
            el->SetAttribute(attr_name, encoded);
            return true;
        }

        bool setCachedTypeClass(Rml::Element* el, std::string_view next_class) {
            if (!el)
                return false;

            constexpr std::string_view kAttr = "data-lfs-tree-type-class";
            const std::string current = el->GetAttribute<Rml::String>(kAttr.data(), "");
            if (current == next_class)
                return false;

            if (!current.empty())
                el->SetClass(current, false);
            if (!next_class.empty())
                el->SetClass(std::string(next_class), true);
            el->SetAttribute(kAttr.data(), std::string(next_class));
            return true;
        }

        [[nodiscard]] const char* typeClass(const core::NodeType type) {
            switch (type) {
            case core::NodeType::SPLAT: return "splat";
            case core::NodeType::GROUP: return "group";
            case core::NodeType::PLY_SEQUENCE: return "ply_sequence";
            case core::NodeType::DATASET: return "dataset";
            case core::NodeType::CAMERA: return "camera";
            case core::NodeType::CAMERA_GROUP: return "camera_group";
            case core::NodeType::CROPBOX: return "cropbox";
            case core::NodeType::ELLIPSOID: return "ellipsoid";
            case core::NodeType::CROP_POLYGON: return "crop_polygon";
            case core::NodeType::POINTCLOUD: return "pointcloud";
            case core::NodeType::MESH: return "mesh";
            case core::NodeType::COLLISION: return "collision";
            case core::NodeType::KEYFRAME_GROUP: return "keyframe_group";
            case core::NodeType::KEYFRAME: return "keyframe";
            case core::NodeType::IMAGE_GROUP: return "group";
            case core::NodeType::IMAGE: return "group";
            }
            return "";
        }

        [[nodiscard]] const char* typeIconSprite(const core::NodeType type, const bool temporal = false) {
            switch (type) {
            case core::NodeType::SPLAT: return temporal ? "icon-splat-temporal" : "icon-splat";
            case core::NodeType::POINTCLOUD: return "icon-pointcloud";
            case core::NodeType::GROUP: return "icon-group";
            case core::NodeType::PLY_SEQUENCE: return "icon-group";
            case core::NodeType::DATASET: return temporal ? "icon-dataset-temporal" : "icon-dataset";
            case core::NodeType::CAMERA:
            case core::NodeType::CAMERA_GROUP: return "icon-camera";
            case core::NodeType::CROPBOX:
            case core::NodeType::CROP_POLYGON: return "icon-cropbox";
            case core::NodeType::ELLIPSOID: return "icon-ellipsoid";
            case core::NodeType::MESH: return "icon-mesh";
            case core::NodeType::COLLISION: return "icon-cropbox";
            case core::NodeType::KEYFRAME_GROUP:
            case core::NodeType::KEYFRAME:
            case core::NodeType::IMAGE_GROUP:
            case core::NodeType::IMAGE: return "";
            }
            return "";
        }

        [[nodiscard]] const char* unicodeIcon(const core::NodeType type) {
            switch (type) {
            case core::NodeType::KEYFRAME_GROUP:
            case core::NodeType::KEYFRAME: return "\u25c6";
            case core::NodeType::IMAGE_GROUP:
            case core::NodeType::IMAGE: return "\u25a3";
            default: return "";
            }
        }

        [[nodiscard]] bool isDeletable(const core::NodeType type, const bool parent_is_dataset) {
            return type != core::NodeType::CAMERA_GROUP &&
                   type != core::NodeType::KEYFRAME &&
                   type != core::NodeType::KEYFRAME_GROUP &&
                   type != core::NodeType::CROPBOX &&
                   type != core::NodeType::ELLIPSOID &&
                   type != core::NodeType::CROP_POLYGON &&
                   !parent_is_dataset;
        }

        [[nodiscard]] bool isRenamable(const core::NodeType type, const bool parent_is_dataset) {
            return type != core::NodeType::CAMERA &&
                   type != core::NodeType::CAMERA_GROUP &&
                   type != core::NodeType::KEYFRAME &&
                   type != core::NodeType::KEYFRAME_GROUP &&
                   type != core::NodeType::CROPBOX &&
                   type != core::NodeType::ELLIPSOID &&
                   type != core::NodeType::CROP_POLYGON &&
                   !parent_is_dataset;
        }

        [[nodiscard]] bool canDrag(const core::NodeType type,
                                   const bool parent_is_dataset,
                                   const bool locked) {
            if (parent_is_dataset || locked)
                return false;
            switch (type) {
            case core::NodeType::SPLAT:
            case core::NodeType::GROUP:
            case core::NodeType::PLY_SEQUENCE:
            case core::NodeType::POINTCLOUD:
            case core::NodeType::MESH:
            case core::NodeType::COLLISION:
                return true;
            default:
                return false;
            }
        }

        [[nodiscard]] std::unordered_set<core::NodeId> buildTrainingDeleteBlockedNodeIds(
            const core::Scene& scene,
            const TrainerManager* trainer) {
            std::unordered_set<core::NodeId> blocked;
            if (!trainer || trainer->canPerform(TrainingAction::DeleteTrainingNode)) {
                return blocked;
            }

            const auto mark_with_ancestors = [&](core::NodeId id) {
                for (const core::SceneNode* node = scene.getNodeById(id);
                     node != nullptr;
                     node = node->parent_id == core::NULL_NODE ? nullptr : scene.getNodeById(node->parent_id)) {
                    blocked.insert(node->id);
                }
            };

            const std::string& training_model_name = scene.getTrainingModelNodeName();
            if (!training_model_name.empty()) {
                const core::NodeId training_model_id = scene.getNodeIdByName(training_model_name);
                if (training_model_id != core::NULL_NODE) {
                    mark_with_ancestors(training_model_id);
                }
            }

            for (const core::SceneNode* node : scene.getNodes()) {
                if (node &&
                    node->type == core::NodeType::CAMERA &&
                    node->camera &&
                    node->training_enabled) {
                    mark_with_ancestors(node->id);
                }
            }

            return blocked;
        }

        [[nodiscard]] bool ctrlDown() {
            const SDL_Keymod mod = SDL_GetModState();
            return (mod & SDL_KMOD_CTRL) != 0 || (mod & SDL_KMOD_GUI) != 0;
        }

        [[nodiscard]] bool shiftDown() {
            return (SDL_GetModState() & SDL_KMOD_SHIFT) != 0;
        }

        [[nodiscard]] std::vector<std::string> splitAction(std::string_view action) {
            std::vector<std::string> parts;
            std::stringstream stream{std::string(action)};
            std::string segment;
            while (std::getline(stream, segment, ':'))
                parts.push_back(segment);
            return parts;
        }

        [[nodiscard]] bool parseNodeId(std::string_view value, core::NodeId& node_id) {
            core::NodeId parsed = core::NULL_NODE;
            const char* const begin = value.data();
            const char* const end = begin + value.size();
            const auto [ptr, ec] = std::from_chars(begin, end, parsed);
            if (ec != std::errc{} || ptr != end)
                return false;
            node_id = parsed;
            return true;
        }

        void saveNodeToDisk(const core::Scene& scene, const core::NodeId node_id) {
            const auto* node = scene.getNodeById(node_id);
            if (!node)
                return;

            std::string default_name = node->name.empty() ? "scene_node" : node->name;
            const auto path = SavePlyFileDialog(default_name);
            if (path.empty())
                return;

            const io::PlySaveOptions options{
                .output_path = path,
                .binary = true,
                .async = false,
                .extra_attributes = {},
                .provenance = core::make_provenance_stamp(),
            };

            io::Result<void> result = std::unexpected(
                io::Error{io::ErrorCode::INTERNAL_ERROR, "uninitialized"});

            switch (node->type) {
            case core::NodeType::POINTCLOUD:
                if (!node->point_cloud || node->point_cloud->size() == 0)
                    return;
                result = io::save_ply(*node->point_cloud, options);
                break;
            case core::NodeType::SPLAT: {
                if (!node->model || node->model->size() == 0)
                    return;
                const auto without_noise = core::without_noise_infill(*node->model);
                result = io::save_ply(without_noise ? *without_noise : *node->model, options);
                break;
            }
            default:
                return;
            }

            lfs::core::Tensor::trim_memory_pool();

            if (!result) {
                LOG_ERROR("Failed to save '{}' to {}: {}",
                          node->name,
                          lfs::core::path_to_utf8(path),
                          result.error().message);
            }
        }

        ContextMenuItem makeAction(std::string label,
                                   std::string action,
                                   const bool separator_before = false,
                                   const bool submenu = false,
                                   const bool active = false,
                                   const bool disabled = false) {
            return ContextMenuItem{
                .label = std::move(label),
                .action = std::move(action),
                .separator_before = separator_before,
                .is_label = false,
                .is_submenu_item = submenu,
                .is_active = active,
                .is_disabled = disabled,
            };
        }

        ContextMenuItem makeLabel(std::string label, const bool separator_before = false) {
            return ContextMenuItem{
                .label = std::move(label),
                .action = {},
                .separator_before = separator_before,
                .is_label = true,
                .is_submenu_item = false,
                .is_active = false,
            };
        }

        std::string prefixedAction(std::string_view payload) {
            return std::string(kContextActionPrefix) + std::string(payload);
        }

    } // namespace

    SceneGraphElement::SceneGraphElement(const Rml::String& tag) : Rml::Element(tag) {
        SetAttribute("tabindex", "0");
    }

    bool SceneGraphElement::ownsContextMenuAction(const std::string_view action) {
        return action.starts_with(kContextActionPrefix);
    }

    void SceneGraphElement::setPanelScreenOffset(const float x, const float y) {
        panel_screen_x_ = x;
        panel_screen_y_ = y;
    }

    std::unordered_set<int> SceneGraphElement::visibleCameraUids() const {
        std::unordered_set<int> result;
        if (last_visible_start_ == kUnsetVisibleRange ||
            last_visible_end_ == kUnsetVisibleRange) {
            return result;
        }
        const auto visible_range = cameraThumbnailVisibleRowRange(
            last_visible_start_, last_visible_end_, flat_rows_.size());
        if (!visible_range)
            return result;
        const auto [start, end] = *visible_range;
        result.reserve(end - start);
        for (size_t i = start; i < end; ++i) {
            const auto snapshot_it = node_snapshots_.find(flat_rows_[i].id);
            if (snapshot_it != node_snapshots_.end() &&
                snapshot_it->second.type == core::NodeType::CAMERA &&
                snapshot_it->second.camera_uid >= 0) {
                result.insert(snapshot_it->second.camera_uid);
            }
        }
        return result;
    }

    void SceneGraphElement::setModelsCollapsed(const bool /*collapsed*/) {
        // The redundant Models header was removed. Keep accepting legacy session
        // state, but never let an old collapsed flag hide the root rows.
        models_collapsed_ = false;
    }

    void SceneGraphElement::applySessionCollapseUuids(
        const std::vector<std::string>& uuids) {
        session_collapsed_uuids_.clear();
        session_collapsed_uuids_.insert(uuids.begin(), uuids.end());
        session_collapse_pending_ = true;
        tree_rebuild_needed_ = true;
        markStateDirty();
    }

    void SceneGraphElement::clearSessionCollapseUuids() {
        session_collapsed_uuids_.clear();
        session_collapse_pending_ = false;
    }

    void SceneGraphElement::setFilterText(const std::string_view text) {
        const std::string next(text);
        if (next == filter_text_)
            return;
        captureRenameBuffer();
        filter_text_ = next;
        tree_rebuild_needed_ = true;
        markStateDirty();
    }

    bool SceneGraphElement::GetIntrinsicDimensions(Rml::Vector2f& dimensions, float& ratio) {
        dimensions = {1.0f, 1.0f};
        ratio = 0.0f;
        return true;
    }

    void SceneGraphElement::OnResize() { dom_dirty_ = true; }

    void SceneGraphElement::OnUpdate() {
        if (const auto* gui = services().guiOrNull()) {
            const auto& transport = gui->sequencerUI();
            const auto revision = transport.sourceTransportRevision();
            const bool playing = transport.controller().isPlaying() ||
                                 transport.controller().state() == PlaybackState::SCRUBBING;
            const bool export_locked = gui->isViewportExportLocked();
            if (transport_revision_ != revision || sequence_playing_ != playing || transport_export_locked_ != export_locked) {
                transport_revision_ = revision;
                sequence_playing_ = playing;
                transport_export_locked_ = export_locked;
                markStateDirty();
            }
        }
        external_context_ = nullptr;
        if (auto* window = services().windowOrNull()) {
            external_context_ = &window->nativeFileDragContext();
            external_context_->pump();
        }
        claimRenameTextInputFocus();
        ensureDom();
        updateExternalTransfer();
        const auto now = std::chrono::steady_clock::now();
        if (ghost_fade_pending_ && drag_ghost_) {
            drag_ghost_->SetProperty("opacity", "1");
            ghost_fade_pending_ = false;
        }
        if (!just_moved_ids_.empty() && now >= just_moved_deadline_) {
            just_moved_ids_.clear();
            markStateDirty();
        }
        if (drag_source_id_ != core::NULL_NODE &&
            auto_expand_deadline_ != std::chrono::steady_clock::time_point{}) {
            updateDragAutoExpand(drag_hovered_id_);
        }
        const bool delete_training_node_allowed = [&] {
            const auto* trainer = services().trainerOrNull();
            return !trainer || trainer->canPerform(TrainingAction::DeleteTrainingNode);
        }();
        if (delete_training_node_allowed != last_delete_training_node_allowed_) {
            last_delete_training_node_allowed_ = delete_training_node_allowed;
            tree_rebuild_needed_ = true;
        }
        bool rebuilt_tree = false;
        if (tree_rebuild_needed_) {
            if (auto* scene_manager = services().sceneOrNull()) {
                const core::Scene& scene = scene_manager->getScene();
                syncSelectionFromScene(scene, scene_manager);

                if (scene.hasNodes()) {
                    captureRenameBuffer();
                    rebuildFlatRows(scene);
                    syncCameraLossIconColors(scene, true);
                    markStateDirty();
                    rebuilt_tree = true;
                } else if (scene_has_nodes_ || !node_snapshots_.empty()) {
                    clear();
                    rebuilt_tree = true;
                }
            }
        }
        const bool frustum_visibility_changed = syncCameraFrustumVisibility();
        syncVisibleRows(rebuilt_tree || frustum_visibility_changed);
    }

    void SceneGraphElement::RenameInputListener::ProcessEvent(Rml::Event& event) {
        if (!owner)
            return;
        auto* target = event.GetTargetElement();
        const auto type = event.GetType();
        if (owner->rename_node_id_ == core::NULL_NODE || !owner->isTextInputTarget(target))
            return;

        if (type == "input" || type == "change") {
            owner->captureRenameBuffer();
            event.StopPropagation();
        } else if (type == "escapecancel") {
            owner->cancelRename();
            event.StopPropagation();
        } else if (type == "keydown") {
            const auto key =
                static_cast<Rml::Input::KeyIdentifier>(event.GetParameter("key_identifier", 0));
            if (key == Rml::Input::KI_RETURN) {
                owner->confirmRename();
                event.StopPropagation();
            }
        }
    }

    SceneGraphElement::~SceneGraphElement() = default;

    void SceneGraphElement::beginExternalTransfer(const core::NodeId id, const bool outside_only, std::vector<core::NodeId> ids) {
#if defined(_WIN32) || defined(__linux__)
        if (external_native_active_ || !external_context_)
            return;
        external_armed_ = false;
        external_provider_ = {};
        external_progress_.reset();
        auto* manager = services().sceneOrNull();
        if (!manager)
            return;
        const auto& scene = manager->getScene();
        if (const auto* trainer = services().trainerOrNull(); trainer && trainer->isRunning()) {
            if (auto* gui = services().guiOrNull())
                gui->enqueueToast({.title = tr("preferences.drag_title"), .message = tr("preferences.drag_pause")});
            return;
        }
        if (ids.empty())
            ids.push_back(id);
        const auto selected = collectSplatDragSelection<core::NodeId>(ids, [&scene](core::NodeId candidate) -> std::optional<SplatDragNode<core::NodeId>> {
            const auto* node = scene.getNodeById(candidate);
            if (!node)
                return std::nullopt;
            return SplatDragNode<core::NodeId>{node->type == core::NodeType::SPLAT ? SplatDragKind::Splat : node->type == core::NodeType::GROUP ? SplatDragKind::Group
                                                                                                                                                : SplatDragKind::Other,
                                               bool(node->model), node->children};
        });
        if (selected.error != SplatDragError::None || selected.splats.empty()) {
            LOG_INFO("[splat-transfer] source hierarchy rejected: reason={} splats={}", static_cast<int>(selected.error), selected.splats.size());
            if (const auto* rejected = scene.getNodeById(selected.failed_node.value_or(id))) {
                external_progress_ = std::make_shared<FileTransferProgressState>(std::make_shared<std::atomic<bool>>(false));
                external_progress_->error_message = LOCF("preferences.drag_rejected_node", rejected->name);
            }
            // Delay user-visible rejection until the gesture actually leaves
            // the app; ordinary internal moves must not show export errors.
        }
        std::vector<std::pair<core::NodeId, core::Uuid>> identity;
        std::vector<std::string> labels;
        for (const auto candidate_id : selected.splats) {
            const auto* node = scene.getNodeById(candidate_id);
            if (!node || node->type != core::NodeType::SPLAT || !node->model)
                return;
            identity.emplace_back(candidate_id, node->uuid);
            labels.push_back(node->name);
        }
        auto* window = SDL_GetMouseFocus();
        if (!window)
            window = SDL_GetKeyboardFocus();
        int width = 0, height = 0, wx = 0, wy = 0;
        if (!window || !SDL_GetWindowSize(window, &width, &height))
            return;
        external_window_ = window;
        SDL_GetWindowPosition(window, &wx, &wy);
        external_window_bounds_ = {wx, wy, wx + width, wy + height};
        float x = 0, y = 0;
        SDL_GetGlobalMouseState(&x, &y);
        if (const auto pointer = external_context_->pointer(window)) {
            x = pointer->x;
            y = pointer->y;
        }
        external_origin_ = {x, y};
        if (identity.empty()) {
            external_outside_only_ = outside_only;
            external_armed_ = true;
            return; // No provider: updateExternalTransfer rejects outside only.
        }
        const auto prefs = UserPreferences::instance().splatDrag();
        // No scene/model pointer or Element is retained by a receiver's data
        // object. Resolve identities again on the UI thread when data is read.
        external_progress_ = std::make_shared<FileTransferProgressState>(std::make_shared<std::atomic<bool>>(false));
        external_provider_ = [identity = std::move(identity), labels = std::move(labels), revision = scene.renderGeneration(), prefs, progress = external_progress_](FileDragTarget target) {
            const auto cancelled = progress->cancelled;
            if (cancelled->load())
                throw std::runtime_error("Transfer already cancelled");
            progress->completed.store(0);
            progress->current_item.store(0);
            progress->error_message.clear();
            bool job_started = false;
            try {
                auto* gui = services().guiOrNull();
                auto* window = services().windowOrNull();
                if (!gui || !window)
                    throw std::runtime_error("Transfer UI unavailable");
                const auto format = prefs.format == "spz" ? core::ExportFormat::SPZ : core::ExportFormat::PLY;
                job_started = gui->asyncTasks().beginDragExport(format, [progress] { progress->requestCancel(); });
                if (!job_started)
                    throw std::runtime_error("Another export is active");
                gui->asyncTasks().reportDragExport(0, LOCF("preferences.drag_item", 1, labels.size(), labels.front()));
                const auto worker_start = gui->asyncTasks().dragExportWorkerStart();
                auto* live = services().sceneOrNull();
                if (!live || live->getScene().renderGeneration() != revision)
                    throw std::runtime_error("Scene changed before transfer");
                const auto* trainer = services().trainerOrNull();
                if (trainer && trainer->isRunning())
                    throw std::runtime_error("Training resumed before transfer");
                auto& scene = live->getScene();
                std::optional<std::shared_lock<std::shared_mutex>> lock;
                if (auto* mutex = scene.liveModelMutex())
                    lock.emplace(*mutex);
                std::vector<SplatTransferSource> sources;
                std::deque<core::SplatData> without_noise;
                for (const auto& [id, uuid] : identity) {
                    const auto* node = scene.getNodeById(id);
                    if (!node || node->uuid != uuid || !node->model)
                        throw SplatTransferError(sources.size(), "Transfer source no longer exists");
                    const auto axes = prefs.format != "ply"               ? SplatDragAxes{}
                                      : target == FileDragTarget::Blender ? SplatDragAxes::blender()
                                                                          : prefs.axes;
                    const core::SplatData* model = node->model.get();
                    if (auto kept = core::without_noise_infill(*model))
                        model = &without_noise.emplace_back(std::move(*kept));
                    sources.push_back({model, scene.getWorldTransform(id), {.format = prefs.format, .name = identity.size() > 1 ? node->name + "-" + uuid.to_string() : node->name, .sh_degree = prefs.sh_degree, .axes = axes}});
                    // Read the iteration beside the paused model snapshot, not
                    // when the drag is armed or after the export has finished.
                    if (trainer && trainer->getState() == TrainingState::Paused &&
                        node->name == scene.getTrainingModelNodeName())
                        sources.back().options.training_step = trainer->getCurrentIteration();
                    sources.back().options.progress = [progress, worker_start, index = sources.size() - 1, count = identity.size()](float fraction) {
                        worker_start();
                        return progress->report(index, count, fraction);
                    };
                }
                auto future = prepareSplatTransferBatch(sources, cancelled);
                lock.reset(); // Owned CPU snapshot, no live model lock during IO.
                auto files = waitForFileTransfer(future, *progress, [gui, window, progress, labels, started = std::chrono::steady_clock::now(), shown = false](int value) mutable {
                    const auto index = std::min(progress->current_item.load(), labels.size() - 1);
                    gui->asyncTasks().reportDragExport(value / 1000.0f, LOCF("preferences.drag_item", index + 1, labels.size(), labels[index]));
                    if (!shown && mayShowTransferProgress(&window->nativeFileDragContext()) && std::chrono::steady_clock::now() - started >= std::chrono::milliseconds(250)) {
                        shown = true;
                        PanelRegistry::instance().set_panel_enabled("lfs.export", true);
                    }
                    if (!window->advanceNativeTransferFrame())
                        progress->requestCancel(); }, std::chrono::milliseconds(1));
                gui->asyncTasks().finishDragExport(false);
                return files;
            } catch (const std::exception& error) {
                progress->error_message = tr("preferences.drag_failed");
                if (const auto* item = dynamic_cast<const SplatTransferError*>(&error); item && item->item_index < labels.size())
                    progress->error_message = LOCF("preferences.drag_failed_item", item->item_index + 1, labels.size(), labels[item->item_index]);
                if (job_started)
                    if (auto* gui = services().guiOrNull())
                        gui->asyncTasks().finishDragExport(progress->user_cancelled.load(), progress->error_message);
                if (progress->user_cancelled.load())
                    LOG_INFO("[splat-transfer] deferred export cancelled");
                else
                    LOG_ERROR("[splat-transfer] deferred export failed: {}", error.what());
                throw;
            } catch (...) {
                progress->error_message = tr("preferences.drag_failed");
                if (job_started)
                    if (auto* gui = services().guiOrNull())
                        gui->asyncTasks().finishDragExport(progress->user_cancelled.load(), progress->error_message);
                LOG_ERROR("[splat-transfer] unknown deferred export failure");
                throw std::runtime_error("Unknown deferred export failure");
            }
        };
        external_outside_only_ = outside_only;
        external_armed_ = true;
#endif
    }

    void SceneGraphElement::updateExternalTransfer() {
#if defined(_WIN32) || defined(__linux__)
        if (external_result_.valid() && external_result_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            external_result_.get();
            external_native_active_ = false;
            external_progress_.reset();
            markStateDirty();
        }
        if (external_native_active_ || !external_armed_ || !external_context_)
            return;
        float x = 0, y = 0;
        auto buttons = SDL_GetGlobalMouseState(&x, &y);
        const auto native_pointer = external_context_->pointer(external_window_);
        if (native_pointer) {
            x = native_pointer->x;
            y = native_pointer->y;
            buttons = native_pointer->held ? SDL_BUTTON_LMASK : 0;
        }
        const auto* keyboard = SDL_GetKeyboardState(nullptr);
        if (!(buttons & SDL_BUTTON_LMASK) || keyboard[SDL_SCANCODE_ESCAPE]) {
            external_armed_ = false;
            external_provider_ = {};
            external_progress_.reset();
            return;
        }
        bool outside = x < external_window_bounds_.x || y < external_window_bounds_.y || x >= external_window_bounds_.z || y >= external_window_bounds_.w;
        if (native_pointer)
            outside = native_pointer->outside;
        else if (const auto native_outside = pointerOutsideApplication(external_window_))
            outside = *native_outside;
        if (glm::length(glm::vec2(x, y) - external_origin_) < 6.0f || (external_outside_only_ && !outside))
            return;
        if (!external_provider_) {
            external_armed_ = false;
            if (auto* gui = services().guiOrNull())
                gui->enqueueToast({.title = tr("preferences.drag_title"), .message = external_progress_ && !external_progress_->error_message.empty() ? external_progress_->error_message : tr("preferences.drag_failed")});
            external_progress_.reset();
            return;
        }
        auto* window_manager = services().windowOrNull();
        if (!window_manager || window_manager->nativeDragScheduler().busy())
            return;
        external_armed_ = false;
        external_native_active_ = true;
        cancelDrag();
        if (auto* context = GetContext())
            context->ProcessMouseButtonCancel(0, 0);
        SDL_CaptureMouse(false);
        const auto window_id = SDL_GetWindowID(external_window_);
        external_result_ = window_manager->nativeDragScheduler().enqueue([provider = std::move(external_provider_), progress = external_progress_, window_id]() mutable {
            FileDragResult result;
            try {
                auto* window = SDL_GetWindowFromID(window_id);
                auto* manager = services().windowOrNull();
                if (!window || !manager)
                    return FileDragResult{FileDragStatus::Cancelled, {}};
                LOG_INFO("[splat-transfer] native drag started at completed frame");
                result = dragFiles(std::move(provider), window, &manager->nativeFileDragContext());
            } catch (const std::exception& error) {
                LOG_ERROR("[splat-transfer] native drag failed: {}", error.what());
                result = {FileDragStatus::Failed, error.what()};
            }
            if (progress->user_cancelled.load())
                result = {FileDragStatus::Cancelled, {}};
            LOG_INFO("[splat-transfer] native drag finished: {} {}", static_cast<int>(result.status), result.error);
            if (result.status == FileDragStatus::Failed || result.status == FileDragStatus::Unsupported)
                if (auto* gui = services().guiOrNull())
                    gui->enqueueToast({.title = tr("preferences.drag_title"), .message = progress->error_message.empty() ? tr("preferences.drag_failed") : progress->error_message});
            return result;
        });
        markStateDirty();
#endif
    }

    void SceneGraphElement::ensureDom() {
        if (content_el_)
            return;

        auto* doc = GetOwnerDocument();
        if (!doc)
            return;

        rename_input_listener_.owner = this;
        AddEventListener("escapecancel", &rename_input_listener_);
        AddEventListener("keydown", &rename_input_listener_, true);

        drag_listener_.owner = this;
        // Drag events can target the scroll container, its scrollbar, or the
        // content element. Capture them at the document so non-row targets
        // clear the previous row hover state. Keyboard capture is document-wide
        // because drag mode does not guarantee that the dragged row remains
        // focused.
        doc->AddEventListener("keydown", &drag_listener_, true);
        doc->AddEventListener("dragstart", &drag_listener_, true);
        doc->AddEventListener("dragover", &drag_listener_, true);
        doc->AddEventListener("dragout", &drag_listener_, true);
        doc->AddEventListener("dragdrop", &drag_listener_, true);
        doc->AddEventListener("dragend", &drag_listener_, true);

        auto content = doc->CreateElement("div");
        content->SetClass("scene-graph-content", true);
        content_el_ = AppendChild(std::move(content));
        if (!content_el_)
            return;

        auto header = doc->CreateElement("div");
        header->SetClass("section-header", true);
        header->SetClass("scene-graph-models-header", true);
        header->SetAttribute("data-role", "models-header");
        header_el_ = content_el_->AppendChild(std::move(header));
        if (!header_el_)
            return;

        auto arrow = doc->CreateElement("span");
        arrow->SetClass("section-arrow", true);
        header_arrow_el_ = header_el_->AppendChild(std::move(arrow));

        auto label = doc->CreateElement("span");
        header_label_el_ = header_el_->AppendChild(std::move(label));
        header_el_->SetProperty("display", "none");

        auto insert_line = doc->CreateElement("div");
        insert_line->SetClass("tree-insert-line", true);
        insert_line->SetProperty("display", "none");
        insertion_line_ = content_el_->AppendChild(std::move(insert_line));
        if (insertion_line_) {
            auto dot = doc->CreateElement("span");
            dot->SetClass("tree-insert-line-dot", true);
            insertion_line_dot_ = insertion_line_->AppendChild(std::move(dot));
        }

        auto ghost = doc->CreateElement("div");
        ghost->SetClass("tree-drag-ghost", true);
        ghost->SetProperty("display", "none");
        drag_ghost_ = content_el_->AppendChild(std::move(ghost));
        if (drag_ghost_) {
            auto icon = doc->CreateElement("img");
            icon->SetClass("row-icon", true);
            icon->SetClass("type-icon", true);
            drag_ghost_icon_ = drag_ghost_->AppendChild(std::move(icon));
            auto name = doc->CreateElement("span");
            drag_ghost_name_ = drag_ghost_->AppendChild(std::move(name));
            auto badge = doc->CreateElement("span");
            badge->SetClass("tree-drag-ghost-badge", true);
            drag_ghost_badge_ = drag_ghost_->AppendChild(std::move(badge));
        }

        dom_dirty_ = true;
    }

    void SceneGraphElement::ensureRowPool(const size_t count) {
        ensureDom();
        auto* doc = GetOwnerDocument();
        if (!content_el_ || !doc)
            return;

        while (row_slots_.size() < count) {
            RowSlot slot;
            auto row = doc->CreateElement("div");
            row->SetClass("tree-row", true);
            row->SetProperty("display", "none");
            slot.root = content_el_->AppendChild(std::move(row));
            if (!slot.root)
                return;

            auto content = doc->CreateElement("span");
            content->SetClass("row-content", true);
            slot.content = slot.root->AppendChild(std::move(content));
            if (!slot.content)
                return;

            auto selection_checkbox = doc->CreateElement("span");
            selection_checkbox->SetClass("tree-checkbox", true);
            selection_checkbox->SetAttribute("data-action", "toggle-select");
            slot.selection_checkbox = slot.content->AppendChild(std::move(selection_checkbox));

            auto expand = doc->CreateElement("span");
            expand->SetClass("expand-toggle", true);
            slot.expand_toggle = slot.content->AppendChild(std::move(expand));

            auto leaf = doc->CreateElement("span");
            leaf->SetClass("leaf-spacer", true);
            slot.leaf_spacer = slot.content->AppendChild(std::move(leaf));

            auto type_icon = doc->CreateElement("img");
            type_icon->SetClass("row-icon", true);
            type_icon->SetClass("type-icon", true);
            slot.type_icon = slot.content->AppendChild(std::move(type_icon));

            auto unicode = doc->CreateElement("span");
            unicode->SetClass("node-icon", true);
            slot.unicode_icon = slot.content->AppendChild(std::move(unicode));

            auto mask_icon = doc->CreateElement("img");
            mask_icon->SetClass("row-icon", true);
            mask_icon->SetClass("mask-icon", true);
            mask_icon->SetAttribute("sprite", "icon-mask");
            slot.mask_icon = slot.content->AppendChild(std::move(mask_icon));

            auto rename_input = doc->CreateElement("input");
            rename_input->SetAttribute("type", "text");
            rename_input->SetClass("rename-input", true);
            rename_input->AddEventListener("input", &rename_input_listener_);
            rename_input->AddEventListener("change", &rename_input_listener_);
            slot.rename_input = slot.content->AppendChild(std::move(rename_input));

            auto node_name = doc->CreateElement("span");
            node_name->SetClass("node-name", true);
            slot.node_name = slot.content->AppendChild(std::move(node_name));

            auto actions = doc->CreateElement("span");
            actions->SetClass("row-actions", true);
            auto* actions_el = slot.content->AppendChild(std::move(actions));

            auto training_slot = doc->CreateElement("span");
            training_slot->SetClass("row-action-slot", true);
            training_slot->SetClass("training-action-slot", true);
            auto* training_slot_el = actions_el->AppendChild(std::move(training_slot));

            auto training_toggle_icon = doc->CreateElement("img");
            training_toggle_icon->SetClass("row-icon", true);
            training_toggle_icon->SetClass("training-toggle-icon", true);
            training_toggle_icon->SetAttribute("data-action", "toggle-training");
            slot.training_toggle_icon = training_slot_el->AppendChild(std::move(training_toggle_icon));

            auto mixed_mark = doc->CreateElement("span");
            mixed_mark->SetClass("training-mixed-mark", true);
            slot.training_mixed_mark = training_slot_el->AppendChild(std::move(mixed_mark));

            auto transport_icon = doc->CreateElement("img");
            transport_icon->SetClass("row-icon", true);
            transport_icon->SetAttribute("data-action", "toggle-source-playback");
            slot.transport_icon = actions_el->AppendChild(std::move(transport_icon));

            auto visibility_slot = doc->CreateElement("span");
            visibility_slot->SetClass("row-action-slot", true);
            auto* visibility_slot_el = actions_el->AppendChild(std::move(visibility_slot));
            auto vis_icon = doc->CreateElement("img");
            vis_icon->SetClass("row-icon", true);
            vis_icon->SetAttribute("data-action", "toggle-vis");
            slot.vis_icon = visibility_slot_el->AppendChild(std::move(vis_icon));

            auto delete_slot = doc->CreateElement("span");
            delete_slot->SetClass("row-action-slot", true);
            auto* delete_slot_el = actions_el->AppendChild(std::move(delete_slot));

            auto trash_icon = doc->CreateElement("img");
            trash_icon->SetClass("row-icon", true);
            trash_icon->SetClass("trash-icon", true);
            trash_icon->SetAttribute("sprite", "icon-trash");
            trash_icon->SetAttribute("data-action", "delete");
            slot.delete_icon = delete_slot_el->AppendChild(std::move(trash_icon));

            row_slots_.push_back(slot);
        }
    }

    void SceneGraphElement::clear() {
        node_snapshots_.clear();
        virtual_camera_views_.clear();
        root_ids_.clear();
        flat_rows_.clear();
        flat_index_by_id_.clear();
        collapsed_ids_.clear();
        selected_ids_.clear();
        click_anchor_id_ = core::NULL_NODE;
        keyboard_cursor_id_ = core::NULL_NODE;
        rename_node_id_ = core::NULL_NODE;
        rename_buffer_.clear();
        rename_conflict_modal_pending_ = false;
        context_menu_node_id_ = core::NULL_NODE;
        drag_source_id_ = core::NULL_NODE;
        drag_node_ids_.clear();
        drag_hovered_id_ = core::NULL_NODE;
        auto_expand_hovered_group_id_ = core::NULL_NODE;
        drop_into_group_id_ = core::NULL_NODE;
        drop_parent_id_ = core::NULL_NODE;
        drop_index_ = -1;
        drop_valid_ = false;
        pending_reveal_node_id_ = core::NULL_NODE;
        scene_has_nodes_ = false;
        root_count_ = 0;
        model_count_ = 0;
        last_training_model_node_name_.clear();
        last_training_model_gaussian_count_ = std::numeric_limits<size_t>::max();
        last_loss_color_trainer_ = nullptr;
        last_loss_color_generation_ = std::numeric_limits<uint64_t>::max();
        last_loss_color_scene_gen_ = std::numeric_limits<uint64_t>::max();
        last_camera_frustum_visible_.reset();
        row_top_dp_cache_.clear();
        last_selection_generation_ = std::numeric_limits<uint32_t>::max();
        last_visible_start_ = kUnsetVisibleRange;
        last_visible_end_ = kUnsetVisibleRange;
        last_bound_dp_ratio_ = -1.0f;
        tree_rebuild_needed_ = false;
        markStateDirty();
    }

    void SceneGraphElement::markStateDirty() {
        ++state_revision_;
        dom_dirty_ = true;
    }

    void SceneGraphElement::claimRenameTextInputFocus() const {
        if (rename_node_id_ == core::NULL_NODE)
            return;
        auto& focus = guiFocusState();
        focus.want_capture_keyboard = true;
        focus.want_text_input = true;
        focus.any_item_active = true;
    }

    void SceneGraphElement::captureRenameBuffer() {
        if (rename_node_id_ == core::NULL_NODE)
            return;
        for (const RowSlot& slot : row_slots_) {
            if (!slot.visible || slot.bound_id != rename_node_id_ || !slot.rename_input)
                continue;
            rename_buffer_ = slot.rename_input->GetAttribute<Rml::String>("value", rename_buffer_);
            return;
        }
    }

    bool SceneGraphElement::syncSelectionFromScene(const core::Scene& scene,
                                                   SceneManager* scene_manager) {
        const uint32_t selection_generation =
            scene_manager ? scene_manager->selectionState().generation() : 0;
        if (selection_generation == last_selection_generation_)
            return false;

        std::unordered_set<core::NodeId> selected_ids;
        if (scene_manager) {
            for (const std::string& name : scene_manager->getSelectedNodeNames()) {
                const core::NodeId id = scene.getNodeIdByName(name);
                if (id != core::NULL_NODE)
                    selected_ids.insert(id);
            }
        }

        last_selection_generation_ = selection_generation;
        if (selected_ids == selected_ids_)
            return false;

        selected_ids_ = std::move(selected_ids);
        if (selected_ids_.size() == 1)
            pending_reveal_node_id_ = *selected_ids_.begin();
        else
            pending_reveal_node_id_ = core::NULL_NODE;
        markStateDirty();
        return true;
    }

    namespace {
        bool isTemporalDataset(const core::Scene& scene, const core::SceneNode& node) {
            return node.type == core::NodeType::DATASET &&
                   std::ranges::any_of(node.children, [&](const auto group_id) {
                       const auto* group = scene.getNodeById(group_id);
                       return group && group->type == core::NodeType::CAMERA_GROUP &&
                              std::ranges::any_of(group->children, [&](const auto camera_id) {
                                  const auto* camera = scene.getNodeById(camera_id);
                                  return camera && camera->camera && camera->camera->capture_seconds().has_value();
                              });
                   });
        }

        bool controlsFrustums(const core::Scene& scene, const core::SceneNode& node, const bool temporal_group) {
            if (node.isExternalPreview())
                return false;
            if (node.type == core::NodeType::CAMERA_GROUP) {
                const auto* parent = scene.getNodeById(node.parent_id);
                return !temporal_group && (!parent || parent->type != core::NodeType::GROUP);
            }
            return node.type == core::NodeType::GROUP &&
                   std::ranges::any_of(node.children, [&](const auto id) {
                       const auto* child = scene.getNodeById(id);
                       return child && child->type == core::NodeType::CAMERA_GROUP;
                   });
        }

    } // namespace

    bool isTrainingTarget(const core::Scene& scene, const core::SceneNode& node) {
        if (node.isExternalPreview())
            return false;
        if (node.type == core::NodeType::CAMERA)
            return node.camera && !node.camera->capture_seconds();
        return node.type == core::NodeType::CAMERA_GROUP &&
               std::ranges::any_of(node.children, [&](const core::NodeId id) {
                   const auto* child = scene.getNodeById(id);
                   return child && child->type == core::NodeType::CAMERA && child->camera && !child->isExternalPreview();
               });
    }

    void SceneGraphElement::captureSceneSnapshot(
        const core::Scene& scene,
        std::unordered_map<core::NodeId, NodeSnapshot>& snapshots,
        std::vector<core::NodeId>& root_ids) {
        const std::unordered_set<core::NodeId> previous_ids = [&] {
            std::unordered_set<core::NodeId> ids;
            ids.reserve(node_snapshots_.size());
            for (const auto& [id, _] : node_snapshots_)
                ids.insert(id);
            return ids;
        }();
        const std::unordered_set<core::NodeId> previous_virtual_camera_ids = [&] {
            std::unordered_set<core::NodeId> ids;
            for (const auto& [id, snap] : node_snapshots_) {
                if (!snap.camera_view_labels.empty())
                    ids.insert(id);
            }
            return ids;
        }();

        const bool undistort_active =
            services().paramsOrNull() ? services().paramsOrNull()->getActiveParams().undistort : false;
        last_undistort_active_ = undistort_active;
        std::vector<std::pair<CameraViewLabelLensSignature, std::vector<std::string>>> view_label_cache;

        const auto nodes = scene.getNodes();
        const auto active_gaussian_counts = scene.getActiveGaussianCountsByNode();
        const auto delete_blocked_ids = buildTrainingDeleteBlockedNodeIds(scene, services().trainerOrNull());
        snapshots.reserve(nodes.size());
        root_ids.reserve(nodes.size());

        for (const core::SceneNode* node : nodes) {
            NodeSnapshot snapshot;
            snapshot.id = node->id;
            snapshot.parent_id = node->parent_id;
            snapshot.children = node->children;
            snapshot.type = node->type;
            snapshot.temporal_dataset = isTemporalDataset(scene, *node);
            snapshot.name = node->name;
            snapshot.temporal_splat = node->type == core::NodeType::SPLAT && node->model && node->model->has_temporal_motion();
            snapshot.temporal_observation = node->camera && node->camera->capture_seconds().has_value();
            snapshot.visible = static_cast<bool>(node->visible);
            snapshot.locked = static_cast<bool>(node->locked);
            snapshot.training_enabled = node->training_enabled;
            snapshot.camera_uid = node->camera_uid;
            if (undistort_active && node->type == core::NodeType::CAMERA && node->camera) {
                snapshot.camera_view_labels = cachedCameraViewLabels(*node->camera, view_label_cache);
            }
            snapshot.has_children = !node->children.empty() || !snapshot.camera_view_labels.empty();
            snapshot.has_mask = node->type == core::NodeType::CAMERA &&
                                (!node->mask_path.empty() ||
                                 (node->camera && node->camera->has_mask()));

            switch (node->type) {
            case core::NodeType::SPLAT:
                if (const auto it = active_gaussian_counts.find(node->id); it != active_gaussian_counts.end())
                    snapshot.label = formatSplatLabel(node->name, it->second);
                else
                    snapshot.label = node->name;
                break;
            case core::NodeType::POINTCLOUD:
                snapshot.label = (node->point_cloud && node->point_cloud->size() > 0)
                                     ? std::format("{}  ({})", node->name, lfs::core::format_count(node->point_cloud->size()))
                                     : node->name;
                break;
            case core::NodeType::MESH:
                snapshot.label = (node->mesh)
                                     ? std::format("{}  ({}V / {}F)", node->name,
                                                   lfs::core::format_count(node->mesh->vertex_count()),
                                                   lfs::core::format_count(node->mesh->face_count()))
                                     : node->name;
                break;
            case core::NodeType::PLY_SEQUENCE: {
                const size_t frame_count = node->gaussian_count.load(std::memory_order_acquire);
                snapshot.label = LOCF(string_keys::Scene::PLY_SEQUENCE_LABEL,
                                      node->name,
                                      lfs::core::format_count(frame_count > 0 ? frame_count : node->children.size()));
                break;
            }
            case core::NodeType::CAMERA_GROUP: {
                const auto counts = scene.getCameraTrainingCounts(node->id, undistort_active);
                snapshot.label = formatCameraGroupLabel(
                    node->name,
                    counts);
                snapshot.training_enabled = counts.enabled == counts.total;
                snapshot.training_mixed = counts.enabled > 0 && counts.enabled < counts.total;
                snapshot.training_enabled_count = counts.enabled;
                snapshot.training_total_count = counts.total;
                break;
            }
            case core::NodeType::KEYFRAME:
                if (node->keyframe)
                    snapshot.label = LOCF(string_keys::Scene::KEYFRAME_NODE_LABEL,
                                          node->keyframe->keyframe_index + 1,
                                          node->keyframe->time);
                else
                    snapshot.label = node->name;
                break;
            default:
                snapshot.label = node->name;
                break;
            }
            // The training ROI and a point cloud's Crop name their role, and the ROI icon takes its colour.
            if (const auto role = node->cropRole()) {
                const auto* owner = scene.getNodeById(node->parent_id);
                if (isPointCloudRoi(scene, *node) || isTrainingRoi(scene, *node)) {
                    snapshot.roi_volume = true;
                    snapshot.label = std::format("{} ({})", snapshot.label, LOC("tool_defs.roi"));
                } else if (*role == core::CropRole::Secondary && owner && isPreTrainingPointCloud(scene, *owner)) {
                    snapshot.label = std::format("{} ({})", snapshot.label, LOC("tool_defs.crop"));
                }
            }
            switch (node->payload_hydration) {
            case core::PayloadHydrationState::Unloaded:
                snapshot.label += "  [Unloaded]";
                break;
            case core::PayloadHydrationState::Hydrating:
                snapshot.label += "  [Loading...]";
                break;
            case core::PayloadHydrationState::Failed:
                snapshot.label += "  [Load failed]";
                break;
            case core::PayloadHydrationState::NotApplicable:
            case core::PayloadHydrationState::Loaded:
                break;
            }

            snapshots.emplace(snapshot.id, std::move(snapshot));
            if (node->parent_id == core::NULL_NODE)
                root_ids.push_back(node->id);
        }

        auto collapsed_ids = collapsed_ids_;
        collapsed_ids_.clear();
        const bool apply_session_collapse =
            session_collapse_pending_ && !snapshots.empty();
        if (apply_session_collapse) {
            const auto session_ids =
                collapsedIdsFromUuids(scene, {session_collapsed_uuids_.begin(),
                                              session_collapsed_uuids_.end()});
            collapsed_ids_ = session_ids;
            session_collapse_pending_ = false;
        } else {
            for (const auto& [id, _] : snapshots) {
                if (collapsed_ids.contains(id))
                    collapsed_ids_.insert(id);
            }
        }

        for (auto& [id, snapshot] : snapshots) {
            const auto* live_node = scene.getNodeById(id);
            const bool is_sky_handle = live_node && core::is_skybox_handle(*live_node);
            const bool read_only = live_node && live_node->isExternalPreview();
            const auto parent_it = snapshots.find(snapshot.parent_id);
            const bool parent_is_dataset =
                parent_it != snapshots.end() && parent_it->second.type == core::NodeType::DATASET;
            snapshot.temporal_camera_group = snapshot.type == core::NodeType::CAMERA_GROUP &&
                                             parent_it != snapshots.end() && parent_it->second.temporal_dataset;
            snapshot.draggable = !is_sky_handle &&
                                 (canDrag(snapshot.type, parent_is_dataset, snapshot.locked) ||
                                  snapshot.type == core::NodeType::SPLAT || snapshot.type == core::NodeType::GROUP);
            snapshot.can_delete = !is_sky_handle &&
                                  ((!read_only && snapshot.temporal_camera_group) ||
                                   (!snapshot.temporal_observation && isDeletable(snapshot.type, parent_is_dataset)));
            snapshot.delete_enabled = snapshot.can_delete &&
                                      !snapshot.locked &&
                                      !delete_blocked_ids.contains(id);
            snapshot.can_rename = !is_sky_handle && isRenamable(snapshot.type, parent_is_dataset);
            snapshot.rename_enabled = snapshot.can_rename && !read_only;
            snapshot.can_toggle_training = live_node && isTrainingTarget(scene, *live_node);
            snapshot.camera_frustum_container = live_node && controlsFrustums(scene, *live_node, snapshot.temporal_camera_group);
            if (snapshot.camera_frustum_container) {
                if (const auto* rendering = services().renderingOrNull())
                    snapshot.visible = rendering->getSettings().show_camera_frustums;
            }
            if (!apply_session_collapse &&
                !previous_ids.contains(id) &&
                snapshot.type == core::NodeType::CAMERA_GROUP &&
                (snapshot.temporal_camera_group ||
                 static_cast<int>(snapshot.children.size()) >= kAutoCollapseCameraGroupThreshold)) {
                collapsed_ids_.insert(id);
            }
            if (!apply_session_collapse &&
                !snapshot.camera_view_labels.empty() &&
                !previous_virtual_camera_ids.contains(id)) {
                collapsed_ids_.insert(id);
            }
        }
    }

    const SceneGraphElement::VirtualCameraView* SceneGraphElement::findVirtualCameraView(
        const core::NodeId id) const {
        const auto it = virtual_camera_views_.find(id);
        return it == virtual_camera_views_.end() ? nullptr : &it->second;
    }

    void SceneGraphElement::appendSnapshotRows(const core::NodeId node_id,
                                               const int depth,
                                               std::vector<FlatRow>& rows,
                                               std::unordered_map<core::NodeId, VirtualCameraView>& virtual_views,
                                               const std::string& filter_text_lower) const {
        const auto it = node_snapshots_.find(node_id);
        if (it == node_snapshots_.end())
            return;

        const NodeSnapshot& snapshot = it->second;

        std::vector<FlatRow> child_rows;
        for (const core::NodeId child_id : snapshot.children)
            appendSnapshotRows(child_id, depth + 1, child_rows, virtual_views, filter_text_lower);

        if (!filter_text_lower.empty() &&
            lowerCopy(snapshot.name).find(filter_text_lower) == std::string::npos) {
            rows.insert(rows.end(), child_rows.begin(), child_rows.end());
            return;
        }

        const bool is_collapsed = collapsed_ids_.contains(snapshot.id);
        rows.push_back(FlatRow{
            .id = snapshot.id,
            .type = snapshot.type,
            .temporal_dataset = snapshot.temporal_dataset,
            .temporal_splat = snapshot.temporal_splat,
            .depth = depth,
            .visible = snapshot.visible,
            .has_children = snapshot.has_children,
            .collapsed = is_collapsed,
            .draggable = snapshot.draggable,
            .training_enabled = snapshot.training_enabled,
            .training_mixed = snapshot.training_mixed,
            .training_enabled_count = snapshot.training_enabled_count,
            .training_total_count = snapshot.training_total_count,
            .can_toggle_training = snapshot.can_toggle_training,
            .name = snapshot.name,
            .label = snapshot.label,
            .node_id_text = std::to_string(snapshot.id),
            .encoded_label = encode(snapshot.label),
            .padding_left_dp = formatDp((selection_markers_visible_ ? 17 : 4) + depth * 16),
            .has_mask = snapshot.has_mask,
            .can_delete = snapshot.can_delete,
            .delete_enabled = snapshot.delete_enabled,
            .can_rename = snapshot.can_rename,
            .rename_enabled = snapshot.rename_enabled,
            .camera_loss_icon_color = snapshot.camera_loss_icon_color,
            .roi_volume = snapshot.roi_volume,
        });
        if (snapshot.has_children && !is_collapsed) {
            rows.insert(rows.end(), child_rows.begin(), child_rows.end());
            if (!snapshot.camera_view_labels.empty()) {
                const std::string sub_padding = formatDp((selection_markers_visible_ ? 17 : 4) + (depth + 1) * 16);
                for (size_t i = 0; i < snapshot.camera_view_labels.size(); ++i) {
                    const int view_idx = static_cast<int>(i);
                    const core::NodeId vid = makeVirtualCameraViewId(snapshot.id, view_idx);
                    const std::string& view_label = snapshot.camera_view_labels[i];
                    virtual_views.emplace(vid, VirtualCameraView{
                                                   .id = vid,
                                                   .parent_id = snapshot.id,
                                                   .camera_uid = snapshot.camera_uid,
                                                   .view_index = view_idx,
                                                   .label = view_label,
                                               });
                    rows.push_back(FlatRow{
                        .id = vid,
                        .type = core::NodeType::CAMERA,
                        .depth = depth + 1,
                        .visible = snapshot.visible,
                        .has_children = false,
                        .collapsed = false,
                        .draggable = false,
                        .training_enabled = snapshot.training_enabled,
                        .can_toggle_training = false,
                        .name = view_label,
                        .label = view_label,
                        .node_id_text = std::to_string(vid),
                        .encoded_label = encode(view_label),
                        .padding_left_dp = sub_padding,
                        .has_mask = false,
                        .can_delete = false,
                        .delete_enabled = false,
                        .can_rename = false,
                        .rename_enabled = false,
                        .is_virtual_camera_view = true,
                        .parent_camera_id = snapshot.id,
                        .camera_uid = snapshot.camera_uid,
                        .camera_view_index = view_idx,
                    });
                }
            }
        }
    }

    void SceneGraphElement::rebuildIndex() {
        flat_index_by_id_.clear();
        flat_index_by_id_.reserve(flat_rows_.size());
        for (size_t i = 0; i < flat_rows_.size(); ++i)
            flat_index_by_id_[flat_rows_[i].id] = i;
    }

    void SceneGraphElement::rebuildFlatRows(const core::Scene& scene) {
        std::unordered_map<core::NodeId, NodeSnapshot> snapshots;
        std::vector<core::NodeId> root_ids;
        captureSceneSnapshot(scene, snapshots, root_ids);

        node_snapshots_ = std::move(snapshots);
        root_ids_ = std::move(root_ids);
        root_count_ = root_ids_.size();
        model_count_ = std::ranges::count_if(node_snapshots_, [](const auto& item) {
            const auto type = item.second.type;
            return type == core::NodeType::SPLAT || type == core::NodeType::POINTCLOUD ||
                   type == core::NodeType::MESH;
        });
        scene_has_nodes_ = !root_ids_.empty();

        if (!scene_has_nodes_) {
            virtual_camera_views_.clear();
            flat_rows_.clear();
            flat_index_by_id_.clear();
            row_top_dp_cache_.clear();
            return;
        }

        std::vector<FlatRow> rows;
        std::unordered_map<core::NodeId, VirtualCameraView> virtual_views;
        const std::string filter_text_lower = lowerCopy(filter_text_);
        for (const core::NodeId root_id : root_ids_)
            appendSnapshotRows(root_id, 0, rows, virtual_views, filter_text_lower);

        virtual_camera_views_ = std::move(virtual_views);
        flat_rows_ = std::move(rows);
        rebuildIndex();
        row_top_dp_cache_.resize(flat_rows_.size());
        for (size_t i = 0; i < row_top_dp_cache_.size(); ++i)
            row_top_dp_cache_[i] = formatDp(static_cast<int>(i) * kRowHeightDpInt);
        tree_rebuild_needed_ = false;

        const auto has_row_id = [this](const core::NodeId id) {
            return node_snapshots_.contains(id) || virtual_camera_views_.contains(id);
        };
        std::erase_if(selected_ids_, [&](const core::NodeId id) {
            return !has_row_id(id);
        });
        if (click_anchor_id_ != core::NULL_NODE && !has_row_id(click_anchor_id_))
            click_anchor_id_ = core::NULL_NODE;
        if (rename_node_id_ != core::NULL_NODE && !node_snapshots_.contains(rename_node_id_)) {
            rename_node_id_ = core::NULL_NODE;
            rename_buffer_.clear();
            rename_conflict_modal_pending_ = false;
        }
        if (context_menu_node_id_ != core::NULL_NODE && !has_row_id(context_menu_node_id_))
            context_menu_node_id_ = core::NULL_NODE;
        if (drag_source_id_ != core::NULL_NODE && !node_snapshots_.contains(drag_source_id_))
            drag_source_id_ = core::NULL_NODE;
        if (drop_into_group_id_ != core::NULL_NODE && !node_snapshots_.contains(drop_into_group_id_))
            drop_into_group_id_ = core::NULL_NODE;
    }

    bool SceneGraphElement::syncTrainingTopologyLabel(const core::Scene& scene,
                                                      const bool update_cached_rows) {
        const std::string& training_model_node_name = scene.getTrainingModelNodeName();
        const size_t gaussian_count = training_model_node_name.empty()
                                          ? 0
                                          : scene.getTrainingModelGaussianCount();

        if (training_model_node_name == last_training_model_node_name_ &&
            gaussian_count == last_training_model_gaussian_count_) {
            return false;
        }

        last_training_model_node_name_ = training_model_node_name;
        last_training_model_gaussian_count_ = gaussian_count;

        if (!update_cached_rows || training_model_node_name.empty())
            return false;

        const core::NodeId node_id = scene.getTrainingModelNodeId();
        const auto snapshot_it = node_snapshots_.find(node_id);
        if (node_id == core::NULL_NODE || snapshot_it == node_snapshots_.end() ||
            snapshot_it->second.type != core::NodeType::SPLAT) {
            return false;
        }

        const std::string label = formatSplatLabel(snapshot_it->second.name, gaussian_count);
        if (label == snapshot_it->second.label)
            return false;

        snapshot_it->second.label = label;
        if (const auto flat_it = flat_index_by_id_.find(node_id);
            flat_it != flat_index_by_id_.end() && flat_it->second < flat_rows_.size()) {
            FlatRow& row = flat_rows_[flat_it->second];
            row.label = label;
            row.encoded_label = encode(label);
        }
        markStateDirty();
        return true;
    }

    bool SceneGraphElement::syncCameraLossIconColors(const core::Scene& scene,
                                                     const bool update_cached_rows) {
        const auto* trainer_manager = services().trainerOrNull();
        const auto* trainer = trainer_manager ? trainer_manager->getTrainer() : nullptr;
        const uint64_t loss_gen = trainer ? trainer->cameraLossColorGeneration() : 0;
        if (trainer == last_loss_color_trainer_ &&
            loss_gen == last_loss_color_generation_ &&
            last_scene_generation_ == last_loss_color_scene_gen_) {
            return false;
        }
        last_loss_color_trainer_ = trainer;
        last_loss_color_generation_ = loss_gen;
        last_loss_color_scene_gen_ = last_scene_generation_;

        std::unordered_map<core::NodeId, std::string> camera_icon_colors;
        if (trainer) {
            std::vector<std::shared_ptr<const core::Camera>> cameras;
            std::vector<core::NodeId> camera_node_ids;
            const auto nodes = scene.getNodes();
            cameras.reserve(nodes.size());
            camera_node_ids.reserve(nodes.size());

            for (const core::SceneNode* node : nodes) {
                if (!node || node->type != core::NodeType::CAMERA || !node->camera ||
                    !node->training_enabled)
                    continue;
                cameras.push_back(node->camera);
                camera_node_ids.push_back(node->id);
            }

            std::vector<std::array<float, 3>> loss_colors;
            if (!cameras.empty() &&
                trainer->fillCameraLossColors(cameras, loss_colors) &&
                loss_colors.size() == cameras.size()) {
                camera_icon_colors.reserve(loss_colors.size());
                for (size_t i = 0; i < loss_colors.size(); ++i) {
                    const auto& color = loss_colors[i];
                    if (!std::isfinite(color[0]) ||
                        !std::isfinite(color[1]) ||
                        !std::isfinite(color[2])) {
                        continue;
                    }

                    camera_icon_colors.emplace(camera_node_ids[i], formatCameraLossIconColor(color));
                }
            }
        }

        bool changed = false;
        for (auto& [id, snapshot] : node_snapshots_) {
            if (snapshot.type != core::NodeType::CAMERA)
                continue;

            std::optional<std::string> next_color;
            if (const auto color_it = camera_icon_colors.find(id); color_it != camera_icon_colors.end())
                next_color = color_it->second;

            if (snapshot.camera_loss_icon_color == next_color)
                continue;

            snapshot.camera_loss_icon_color = std::move(next_color);
            if (update_cached_rows) {
                if (const auto flat_it = flat_index_by_id_.find(id);
                    flat_it != flat_index_by_id_.end() && flat_it->second < flat_rows_.size()) {
                    flat_rows_[flat_it->second].camera_loss_icon_color = snapshot.camera_loss_icon_color;
                }
            }
            changed = true;
        }

        if (changed)
            markStateDirty();
        return changed;
    }

    bool SceneGraphElement::syncCameraFrustumVisibility() {
        const auto* rendering = services().renderingOrNull();
        if (!rendering)
            return false;

        const bool visible = rendering->getSettings().show_camera_frustums;
        if (last_camera_frustum_visible_.has_value() && *last_camera_frustum_visible_ == visible)
            return false;
        last_camera_frustum_visible_ = visible;

        bool changed = false;
        for (auto& [id, snapshot] : node_snapshots_) {
            if (!snapshot.camera_frustum_container || snapshot.visible == visible)
                continue;

            snapshot.visible = visible;
            if (const auto flat_it = flat_index_by_id_.find(id);
                flat_it != flat_index_by_id_.end() && flat_it->second < flat_rows_.size()) {
                flat_rows_[flat_it->second].visible = visible;
            }
            changed = true;
        }

        if (changed)
            markStateDirty();
        return changed;
    }

    bool SceneGraphElement::syncFromScene(const PanelDrawContext& ctx) {
        claimRenameTextInputFocus();

        const auto* scene = ctx.scene;
        auto* scene_manager = services().sceneOrNull();
        const bool invert_masks =
            services().paramsOrNull() ? services().paramsOrNull()->getActiveParams().invert_masks
                                      : false;
        const bool undistort_active =
            services().paramsOrNull() ? services().paramsOrNull()->getActiveParams().undistort
                                      : false;

        bool changed = false;
        const float dp_ratio = currentDpRatio(this);
        if (std::abs(dp_ratio - last_bound_dp_ratio_) > 0.001f) {
            markStateDirty();
            changed = true;
        }

        if (invert_masks != invert_masks_) {
            invert_masks_ = invert_masks;
            markStateDirty();
            changed = true;
        }

        if (undistort_active != last_undistort_active_) {
            last_undistort_active_ = undistort_active;
            tree_rebuild_needed_ = true;
            markStateDirty();
            changed = true;
        }

        if (!scene || !scene->hasNodes()) {
            if (scene_has_nodes_ || !node_snapshots_.empty()) {
                clear();
                changed = true;
            }
            syncVisibleRows(true);
            return changed;
        }

        changed |= syncSelectionFromScene(*scene, scene_manager);

        const bool tree_needs_rebuild =
            tree_rebuild_needed_ || last_scene_generation_ != ctx.scene_generation;
        if (tree_needs_rebuild) {
            captureRenameBuffer();
            rebuildFlatRows(*scene);
            last_scene_generation_ = ctx.scene_generation;
            last_camera_frustum_visible_.reset();
            last_loss_color_scene_gen_ = std::numeric_limits<uint64_t>::max();
            syncTrainingTopologyLabel(*scene, false);
            syncCameraLossIconColors(*scene, true);
            markStateDirty();
            changed = true;
        } else {
            changed |= syncTrainingTopologyLabel(*scene, true);
            changed |= syncCameraLossIconColors(*scene, true);
        }
        changed |= syncCameraFrustumVisibility();

        if (pending_reveal_node_id_ != core::NULL_NODE) {
            const auto target_it = node_snapshots_.find(pending_reveal_node_id_);
            if (target_it == node_snapshots_.end()) {
                pending_reveal_node_id_ = core::NULL_NODE;
            } else {
                if (models_collapsed_) {
                    models_collapsed_ = false;
                    markStateDirty();
                    changed = true;
                }
                if (!flat_index_by_id_.contains(pending_reveal_node_id_)) {
                    bool expanded_any = false;
                    for (core::NodeId ancestor = target_it->second.parent_id;
                         ancestor != core::NULL_NODE;) {
                        if (collapsed_ids_.erase(ancestor) > 0)
                            expanded_any = true;
                        const auto parent_it = node_snapshots_.find(ancestor);
                        if (parent_it == node_snapshots_.end())
                            break;
                        ancestor = parent_it->second.parent_id;
                    }
                    if (expanded_any) {
                        rebuildFlatRows(*scene);
                        markStateDirty();
                        changed = true;
                    }
                }
            }
        }

        if (changed)
            syncVisibleRows(true);

        if (pending_reveal_node_id_ != core::NULL_NODE) {
            if (flat_index_by_id_.contains(pending_reveal_node_id_)) {
                scrollNodeIntoViewCentered(pending_reveal_node_id_);
                syncVisibleRows(true);
            }
            pending_reveal_node_id_ = core::NULL_NODE;
        }

        return changed;
    }

    void SceneGraphElement::updateHeader() {
        // Kept as a no-op while legacy session fields remain readable.
    }

    void SceneGraphElement::updateContentHeight() {
        if (!content_el_)
            return;

        if (!scene_has_nodes_) {
            if (last_content_height_ != 0.0f) {
                content_el_->SetProperty("height", "0dp");
                last_content_height_ = 0.0f;
            }
            return;
        }

        const float total_height = static_cast<float>(flat_rows_.size()) * kRowHeightDp;
        if (std::abs(total_height - last_content_height_) < 0.01f)
            return;

        content_el_->SetProperty("height", std::format("{:.1f}dp", total_height));
        last_content_height_ = total_height;
    }

    void SceneGraphElement::hideRow(RowSlot& slot) {
        if (!slot.root)
            return;
        if (!slot.visible && slot.bound_id == core::NULL_NODE)
            return;
        setCachedProperty(slot.root, "display", "none");
        slot.bound_id = core::NULL_NODE;
        slot.visible = false;
    }

    void SceneGraphElement::bindRow(RowSlot& slot, const FlatRow& row, const size_t absolute_index) {
        if (row.is_virtual_camera_view) {
            setCachedProperty(slot.root, "display", "block");
            setCachedAttribute(slot.root, "data-node-id", row.node_id_text);
            if (absolute_index < row_top_dp_cache_.size())
                setCachedProperty(slot.root, "top", row_top_dp_cache_[absolute_index]);
            else
                setCachedProperty(slot.root, "top",
                                  formatDp(static_cast<int>(absolute_index) * kRowHeightDpInt));
            setCachedProperty(slot.root, "padding-left", row.padding_left_dp);
            setCachedProperty(slot.root, "drag", "none");
            setCachedClass(slot.root, "even", absolute_index % 2 == 0);
            setCachedClass(slot.root, "odd", absolute_index % 2 == 1);
            setCachedClass(slot.root, "selected", selected_ids_.contains(row.id));
            setCachedClass(slot.root, "selection-partial", false);
            setCachedClass(slot.root, "keyboard-cursor", keyboard_cursor_id_ == row.id);
            setCachedClass(slot.root, "drop-target", false);
            setCachedClass(slot.root, "dragging", false);
            setCachedClass(slot.root, "just-moved", false);
            setCachedProperty(slot.transport_icon, "display", "none");
            setCachedProperty(slot.vis_icon, "display", "none");
            setCachedProperty(slot.selection_checkbox, "display", "none");
            setCachedProperty(slot.delete_icon, "display", "none");
            setCachedProperty(slot.training_toggle_icon, "display", "none");
            setCachedProperty(slot.training_mixed_mark, "display", "none");
            setCachedTypeClass(slot.type_icon, typeClass(core::NodeType::CAMERA));
            setCachedTypeClass(slot.unicode_icon, typeClass(core::NodeType::CAMERA));
            setCachedAttribute(slot.type_icon, "sprite", "icon-camera");
            setCachedOptionalProperty(slot.type_icon, "image-color", std::nullopt);
            setCachedProperty(slot.type_icon, "display", "inline");
            setCachedProperty(slot.unicode_icon, "display", "none");
            setCachedProperty(slot.mask_icon, "display", "none");
            setCachedProperty(slot.expand_toggle, "display", "none");
            setCachedProperty(slot.leaf_spacer, "display", "inline");
            setCachedProperty(slot.rename_input, "display", "none");
            setCachedProperty(slot.node_name, "display", "block");
            setCachedClass(slot.node_name, "training-disabled", !row.training_enabled);
            setCachedInnerRml(slot.node_name, row.encoded_label);
            slot.bound_id = row.id;
            slot.visible = true;
            return;
        }

        const auto snapshot_it = node_snapshots_.find(row.id);
        if (snapshot_it == node_snapshots_.end()) {
            hideRow(slot);
            return;
        }
        const NodeSnapshot& snapshot = snapshot_it->second;

        setCachedProperty(slot.root, "display", "block");
        setCachedAttribute(slot.root, "data-node-id", row.node_id_text);
        if (absolute_index < row_top_dp_cache_.size())
            setCachedProperty(slot.root, "top", row_top_dp_cache_[absolute_index]);
        else
            setCachedProperty(slot.root, "top",
                              formatDp(static_cast<int>(absolute_index) * kRowHeightDpInt));
        setCachedProperty(slot.root, "padding-left", row.padding_left_dp);
        setCachedProperty(slot.root, "drag", row.draggable ? "drag-drop" : "none");
        setCachedClass(slot.root, "even", absolute_index % 2 == 0);
        setCachedClass(slot.root, "odd", absolute_index % 2 == 1);
        const auto [checkbox_checked, checkbox_mixed] = checkboxState(row.id);
        setCachedClass(slot.root, "selected", selected_ids_.contains(row.id) || checkbox_checked);
        setCachedClass(slot.root, "selection-partial", checkbox_mixed);
        setCachedClass(slot.root, "keyboard-cursor", keyboard_cursor_id_ == row.id);
        setCachedClass(slot.root, "drop-target", drop_into_group_id_ == row.id);
        setCachedClass(slot.root, "dragging",
                       std::ranges::find(drag_node_ids_, row.id) != drag_node_ids_.end());
        setCachedClass(slot.root, "just-moved", just_moved_ids_.contains(row.id));

        std::optional<PlySourceTransport> transport;
        const auto* gui = services().guiOrNull();
        if (gui && (snapshot.type == core::NodeType::PLY_SEQUENCE || snapshot.type == core::NodeType::SPLAT)) {
            const auto* manager = services().sceneOrNull();
            if (const auto* node = manager ? manager->getScene().getNodeById(row.id) : nullptr)
                transport = gui->sequencerUI().plySourceTransport(node->uuid);
        }
        setCachedProperty(slot.transport_icon, "display", transport ? "inline" : "none");
        if (transport) {
            setCachedAttribute(slot.transport_icon, "data-node-id", row.node_id_text);
            setCachedAttribute(slot.transport_icon, "src", transport->playing ? "../icon/sequencer/pause.png" : "../icon/sequencer/play.png");
            setCachedAttribute(slot.transport_icon, "data-tooltip", transport->playing ? "tooltip.seq_pause" : "tooltip.seq_play");
        }
        setCachedAttribute(slot.vis_icon, "data-node-id", row.node_id_text);
        setCachedProperty(slot.vis_icon, "display", snapshot.temporal_observation ? "none" : "inline");
        setCachedAttribute(slot.vis_icon, "sprite", row.visible ? "icon-visible" : "icon-hidden");
        setCachedClass(slot.vis_icon, "icon-vis-on", row.visible);
        setCachedClass(slot.vis_icon, "icon-vis-off", !row.visible);

        setCachedAttribute(slot.selection_checkbox, "data-node-id", row.node_id_text);
        setCachedProperty(slot.selection_checkbox, "display",
                          selection_markers_visible_ ? "inline-block" : "none");
        setCachedClass(slot.selection_checkbox, "checked", checkbox_checked);
        setCachedClass(slot.selection_checkbox, "mixed", checkbox_mixed);
        setCachedInnerRml(slot.selection_checkbox, checkbox_mixed ? "\u2212" : "");

        const bool keyframe = row.type == core::NodeType::KEYFRAME;
        setCachedAttribute(slot.delete_icon, "data-node-id", row.node_id_text);
        setCachedProperty(slot.delete_icon, "display", row.can_delete || keyframe ? "inline" : "none");
        setCachedClass(slot.delete_icon, "trash-disabled",
                       keyframe ? snapshot.locked : row.can_delete && !row.delete_enabled);

        setCachedAttribute(slot.training_toggle_icon, "data-node-id", row.node_id_text);
        setCachedProperty(slot.training_toggle_icon, "display", row.can_toggle_training ? "inline" : "none");
        setCachedAttribute(slot.training_toggle_icon, "sprite",
                           row.training_enabled ? "icon-unlocked" : "icon-locked");
        const std::string training_title = row.training_mixed
                                               ? std::format("{} / {}",
                                                             lfs::core::format_count(row.training_enabled_count),
                                                             lfs::core::format_count(row.training_total_count))
                                           : row.training_enabled
                                               ? tr(string_keys::Scene::DISABLE_FOR_TRAINING)
                                               : tr(string_keys::Scene::ENABLE_FOR_TRAINING);
        setCachedAttribute(slot.training_toggle_icon, "title", training_title);
        setCachedClass(slot.training_toggle_icon, "training-disabled", !row.training_enabled);
        setCachedClass(slot.training_toggle_icon, "training-mixed", row.training_mixed);
        setCachedProperty(slot.training_mixed_mark, "display", row.training_mixed ? "block" : "none");

        const std::string_view icon_sprite = typeIconSprite(row.type, row.temporal_dataset || row.temporal_splat);
        const std::string_view unicode = unicodeIcon(row.type);
        setCachedTypeClass(slot.type_icon, typeClass(row.type));
        setCachedTypeClass(slot.unicode_icon, typeClass(row.type));

        if (!icon_sprite.empty()) {
            setCachedAttribute(slot.type_icon, "sprite", std::string(icon_sprite));
            setCachedOptionalProperty(slot.type_icon, "image-color",
                                      row.roi_volume ? std::optional<std::string>{"rgba(179, 77, 255, 255)"}
                                                     : row.camera_loss_icon_color);
            setCachedProperty(slot.type_icon, "display", "inline");
            setCachedProperty(slot.unicode_icon, "display", "none");
        } else if (!unicode.empty()) {
            setCachedOptionalProperty(slot.type_icon, "image-color", std::nullopt);
            setCachedInnerRml(slot.unicode_icon, std::string(unicode));
            setCachedProperty(slot.unicode_icon, "display", "inline");
            setCachedProperty(slot.type_icon, "display", "none");
        } else {
            setCachedOptionalProperty(slot.type_icon, "image-color", std::nullopt);
            setCachedProperty(slot.type_icon, "display", "none");
            setCachedProperty(slot.unicode_icon, "display", "none");
        }

        setCachedProperty(slot.mask_icon, "display", row.has_mask ? "inline" : "none");
        setCachedClass(slot.mask_icon, "mask-inverted", row.has_mask && invert_masks_);

        if (row.has_children) {
            setCachedInnerRml(slot.expand_toggle, row.collapsed ? "\u25B6" : "\u25BC");
            setCachedProperty(slot.expand_toggle, "display", "inline");
            setCachedAttribute(slot.expand_toggle, "data-node-id", row.node_id_text);
            setCachedProperty(slot.leaf_spacer, "display", "none");
        } else {
            setCachedProperty(slot.expand_toggle, "display", "none");
            setCachedProperty(slot.leaf_spacer, "display", "inline");
        }

        const bool renaming = rename_node_id_ == row.id;
        setCachedAttribute(slot.rename_input, "data-node-id", row.node_id_text);
        setCachedProperty(slot.rename_input, "display", renaming ? "inline" : "none");
        setCachedProperty(slot.node_name, "display", renaming ? "none" : "block");
        setCachedClass(slot.node_name, "training-disabled",
                       !row.training_enabled && (row.type == core::NodeType::CAMERA ||
                                                 (snapshot.temporal_camera_group && !row.training_mixed)));
        setCachedInnerRml(slot.node_name, row.encoded_label);
        if (renaming) {
            if (rename_buffer_.empty())
                rename_buffer_ = snapshot.name;
            setCachedAttribute(slot.rename_input, "value", rename_buffer_);
            if (rename_focus_pending_ && slot.rename_input->Focus()) {
                if (auto* input = dynamic_cast<Rml::ElementFormControlInput*>(slot.rename_input))
                    input->Select();
                rename_focus_pending_ = false;
            }
        }

        slot.bound_id = row.id;
        slot.visible = true;
    }

    void SceneGraphElement::syncVisibleRows(const bool force) {
        ensureDom();
        if (!content_el_)
            return;

        claimRenameTextInputFocus();
        captureRenameBuffer();
        updateHeader();
        updateContentHeight();

        const float dp_ratio = currentDpRatio(this);
        const bool dp_ratio_changed = std::abs(dp_ratio - last_bound_dp_ratio_) > 0.001f;
        const float row_height = kRowHeightDp * dp_ratio;
        const float client_height = GetClientHeight();
        const float scroll_top = GetScrollTop();
        const bool has_prev_window =
            last_visible_start_ != kUnsetVisibleRange && last_visible_end_ != kUnsetVisibleRange;
        const size_t prev_start = has_prev_window ? last_visible_start_ : 0;
        const size_t prev_end = has_prev_window ? last_visible_end_ : 0;
        const size_t prev_count = has_prev_window ? prev_end - prev_start : 0;

        if (!scene_has_nodes_ || client_height <= 0.0f) {
            for (RowSlot& slot : row_slots_)
                hideRow(slot);
            last_visible_start_ = 0;
            last_visible_end_ = 0;
            last_bound_revision_ = state_revision_;
            last_bound_dp_ratio_ = dp_ratio;
            last_client_height_ = client_height;
            return;
        }

        const size_t start = std::max(0, static_cast<int>(scroll_top / row_height) - kOverscanRows);
        const size_t visible_count = static_cast<size_t>(std::max(
            1, static_cast<int>(std::ceil(client_height / row_height)) + kOverscanRows * 2));
        const size_t end = std::min(flat_rows_.size(), start + visible_count);

        if (!force &&
            last_bound_revision_ == state_revision_ &&
            last_visible_start_ == start &&
            last_visible_end_ == end &&
            std::abs(client_height - last_client_height_) < 0.5f &&
            !dp_ratio_changed &&
            !dom_dirty_) {
            return;
        }

        ensureRowPool(visible_count);

        bool rebound_incrementally = false;
        const bool scrolling = has_prev_window && start != prev_start;
        setCachedClass(content_el_, "no-anim", scrolling || !has_prev_window);
        const size_t next_count = end - start;
        const bool state_unchanged =
            !force && last_bound_revision_ == state_revision_ && !dom_dirty_ &&
            std::abs(client_height - last_client_height_) < 0.5f &&
            !dp_ratio_changed;
        if (state_unchanged && prev_count == next_count && prev_count > 0) {
            const ptrdiff_t delta =
                static_cast<ptrdiff_t>(start) - static_cast<ptrdiff_t>(prev_start);
            if (delta > 0 && static_cast<size_t>(delta) < prev_count) {
                const size_t shift = static_cast<size_t>(delta);
                std::rotate(row_slots_.begin(),
                            row_slots_.begin() + static_cast<ptrdiff_t>(shift),
                            row_slots_.begin() + static_cast<ptrdiff_t>(prev_count));
                for (size_t pool_index = prev_count - shift; pool_index < prev_count; ++pool_index) {
                    const size_t absolute_index = start + pool_index;
                    bindRow(row_slots_[pool_index], flat_rows_[absolute_index], absolute_index);
                }
                rebound_incrementally = true;
            } else if (delta < 0 && static_cast<size_t>(-delta) < prev_count) {
                const size_t shift = static_cast<size_t>(-delta);
                std::rotate(row_slots_.begin(),
                            row_slots_.begin() + static_cast<ptrdiff_t>(prev_count - shift),
                            row_slots_.begin() + static_cast<ptrdiff_t>(prev_count));
                for (size_t pool_index = 0; pool_index < shift; ++pool_index) {
                    const size_t absolute_index = start + pool_index;
                    bindRow(row_slots_[pool_index], flat_rows_[absolute_index], absolute_index);
                }
                rebound_incrementally = true;
            }
        }

        if (!rebound_incrementally) {
            std::unordered_map<core::NodeId, size_t> old_slots;
            old_slots.reserve(row_slots_.size());
            for (size_t i = 0; i < row_slots_.size(); ++i) {
                if (row_slots_[i].bound_id != core::NULL_NODE)
                    old_slots.emplace(row_slots_[i].bound_id, i);
            }
            std::vector<bool> used(row_slots_.size(), false);
            size_t fallback = 0;
            for (size_t absolute_index = start; absolute_index < end; ++absolute_index) {
                const auto old_it = old_slots.find(flat_rows_[absolute_index].id);
                size_t pool_index = old_it != old_slots.end() ? old_it->second : row_slots_.size();
                if (pool_index == row_slots_.size() || used[pool_index]) {
                    while (fallback < row_slots_.size() && used[fallback])
                        ++fallback;
                    if (fallback == row_slots_.size())
                        break;
                    pool_index = fallback++;
                }
                used[pool_index] = true;
                bindRow(row_slots_[pool_index], flat_rows_[absolute_index], absolute_index);
            }
            for (size_t pool_index = 0; pool_index < row_slots_.size(); ++pool_index)
                if (!used[pool_index])
                    hideRow(row_slots_[pool_index]);
        } else {
            for (size_t pool_index = next_count; pool_index < row_slots_.size(); ++pool_index)
                hideRow(row_slots_[pool_index]);
        }
        setCachedClass(content_el_, "no-anim", false);

        last_visible_start_ = start;
        last_visible_end_ = end;
        last_bound_revision_ = state_revision_;
        last_bound_dp_ratio_ = dp_ratio;
        last_client_height_ = client_height;
        dom_dirty_ = false;
    }

    void SceneGraphElement::scrollNodeIntoView(const core::NodeId node_id) {
        const auto it = flat_index_by_id_.find(node_id);
        if (it == flat_index_by_id_.end())
            return;

        const float dp_ratio = currentDpRatio(this);
        const float row_height = kRowHeightDp * dp_ratio;
        const float row_top = static_cast<float>(it->second) * row_height;
        const float row_bottom = row_top + row_height;
        const float scroll_top = GetScrollTop();
        const float view_h = GetClientHeight();

        if (row_top < scroll_top)
            SetScrollTop(row_top);
        else if (row_bottom > scroll_top + view_h)
            SetScrollTop(row_bottom - view_h);
    }

    void SceneGraphElement::scrollNodeIntoViewCentered(const core::NodeId node_id) {
        const auto it = flat_index_by_id_.find(node_id);
        if (it == flat_index_by_id_.end())
            return;

        const float view_h = GetClientHeight();
        if (view_h <= 0.0f) {
            scrollNodeIntoView(node_id);
            return;
        }

        const float dp_ratio = currentDpRatio(this);
        const float row_height = kRowHeightDp * dp_ratio;
        const float row_top = static_cast<float>(it->second) * row_height;
        const float content_h = static_cast<float>(flat_rows_.size()) * row_height;
        const float max_scroll = std::max(0.0f, content_h - view_h);
        const float desired = row_top + 0.5f * row_height - 0.5f * view_h;
        SetScrollTop(std::clamp(desired, 0.0f, max_scroll));
    }

    void SceneGraphElement::focusTree() {
        if (rename_node_id_ == core::NULL_NODE) {
            SetAttribute("tabindex", "0");
            Focus();
        }
    }

    void SceneGraphElement::beginRename(const core::NodeId node_id) {
        const auto it = node_snapshots_.find(node_id);
        if (it == node_snapshots_.end() || !it->second.rename_enabled)
            return;
        rename_node_id_ = node_id;
        rename_buffer_ = it->second.name;
        rename_focus_pending_ = true;
        markStateDirty();
        syncVisibleRows(true);
    }

    void SceneGraphElement::confirmRename() {
        if (rename_node_id_ == core::NULL_NODE || rename_conflict_modal_pending_)
            return;
        captureRenameBuffer();
        auto* scene_manager = services().sceneOrNull();
        auto* scene = scene_manager ? &scene_manager->getScene() : nullptr;
        if (!scene)
            return;

        const auto it = node_snapshots_.find(rename_node_id_);
        if (it == node_snapshots_.end())
            return;
        if (!it->second.rename_enabled) {
            cancelRename();
            return;
        }

        const std::string next_name = rename_buffer_.empty() ? it->second.name : rename_buffer_;
        if (next_name != it->second.name) {
            const core::NodeId existing_id = scene->getNodeIdByName(next_name);
            if (existing_id != core::NULL_NODE && existing_id != rename_node_id_) {
                LOG_WARN("Scene node rename rejected: name '{}' is already in use", next_name);
                auto* gui = services().guiOrNull();
                if (!gui)
                    return;

                const core::NodeId rename_node_id = rename_node_id_;
                const std::string rename_button = tr(string_keys::Scene::RENAME);
                rename_conflict_modal_pending_ = true;

                lfs::core::ModalRequest request;
                request.title = tr(string_keys::Scene::RENAME_CONFLICT_TITLE);
                request.style = lfs::core::ModalStyle::Warning;
                request.width_dp = 440;
                request.body_rml = encode(LOCF(string_keys::Scene::RENAME_CONFLICT_MESSAGE, next_name));
                request.buttons = {
                    {tr(string_keys::Common::CANCEL), "secondary"},
                    {rename_button, "primary"},
                };
                request.on_result = [this, rename_node_id, rename_button](
                                        const lfs::core::ModalResult& result) {
                    rename_conflict_modal_pending_ = false;
                    if (result.button_label == rename_button && rename_node_id_ == rename_node_id) {
                        rename_focus_pending_ = true;
                        markStateDirty();
                        syncVisibleRows(true);
                    } else {
                        cancelRename();
                    }
                };
                request.on_cancel = [this] {
                    rename_conflict_modal_pending_ = false;
                    cancelRename();
                };
                gui->enqueueModal(std::move(request));
                return;
            }
            cmd::RenameNodeById{.node_id = static_cast<int32_t>(rename_node_id_), .new_name = next_name}.emit();
        }

        rename_node_id_ = core::NULL_NODE;
        rename_buffer_.clear();
        rename_conflict_modal_pending_ = false;
        markStateDirty();
        syncVisibleRows(true);
    }

    void SceneGraphElement::cancelRename() {
        if (rename_node_id_ == core::NULL_NODE)
            return;
        rename_node_id_ = core::NULL_NODE;
        rename_buffer_.clear();
        rename_conflict_modal_pending_ = false;
        markStateDirty();
    }

    void SceneGraphElement::handleInlineAction(const std::string& action, const core::NodeId node_id) {
        auto* scene_manager = services().sceneOrNull();
        auto* scene = scene_manager ? &scene_manager->getScene() : nullptr;
        if (!scene)
            return;

        const auto* node = scene->getNodeById(node_id);
        if (!node)
            return;

        if (action == "toggle-source-playback") {
            if (auto* gui = services().guiOrNull())
                (void)gui->sequencerUI().applyPlySourceTransport(node->uuid, {.toggle = true});
        } else if (action == "toggle-select") {
            toggleCheckboxSelection(node_id);
        } else if (action == "toggle-vis") {
            if (const auto snapshot_it = node_snapshots_.find(node_id);
                snapshot_it != node_snapshots_.end() && snapshot_it->second.camera_frustum_container) {
                if (auto* rendering = services().renderingOrNull()) {
                    auto settings = rendering->getSettings();
                    settings.show_camera_frustums = !settings.show_camera_frustums;
                    rendering->updateSettings(settings);
                    if (auto* const viewer = lfs::python::get_visualizer()) {
                        viewer->projectMarkSessionChapterCommitted("VIEW");
                    }
                    syncCameraFrustumVisibility();
                }
                return;
            }
            if (auto it = node_snapshots_.find(node_id); it != node_snapshots_.end()) {
                it->second.visible = !static_cast<bool>(node->visible);
                markStateDirty();
            }
            cmd::SetNodeVisibilityById{
                .node_id = static_cast<int32_t>(node_id),
                .visible = !static_cast<bool>(node->visible)}
                .emit();
        } else if (action == "delete") {
            if (node->type != core::NodeType::KEYFRAME) {
                const auto snapshot_it = node_snapshots_.find(node_id);
                if (snapshot_it == node_snapshots_.end() || !snapshot_it->second.delete_enabled)
                    return;
            }
            requestDeleteNodes({node_id});
        } else if (action == "toggle-training") {
            if (node->type == core::NodeType::CAMERA) {
                const auto result = scene_manager->setCameraTrainingEnabledWithHistory(
                    node_id, !node->training_enabled);
                if (!result) {
                    if (auto* gui = services().guiOrNull())
                        gui->enqueueToast({.title = tr("scene.camera_selection"),
                                           .message = std::string(result.error().user_message())});
                }
            } else if (node->type == core::NodeType::CAMERA_GROUP) {
                const auto counts = scene->getCameraTrainingCounts(node_id);
                toggleChildrenTraining(node_id, counts.enabled != counts.total);
            }
            tree_rebuild_needed_ = true;
            markStateDirty();
        }
    }

    std::pair<bool, bool> SceneGraphElement::checkboxState(const core::NodeId node_id) const {
        const auto it = node_snapshots_.find(node_id);
        if (it == node_snapshots_.end())
            return {false, false};
        if (it->second.children.empty())
            return {selected_ids_.contains(node_id), false};

        bool any_selected = false;
        bool all_selected = true;
        for (const core::NodeId child_id : it->second.children) {
            const auto [child_checked, child_mixed] = checkboxState(child_id);
            any_selected = any_selected || child_checked || child_mixed;
            all_selected = all_selected && child_checked && !child_mixed;
        }
        return {all_selected && any_selected, any_selected && !all_selected};
    }

    void SceneGraphElement::collectCheckboxSelectionIds(
        const core::NodeId node_id,
        std::vector<core::NodeId>& ids) const {
        const auto it = node_snapshots_.find(node_id);
        if (it == node_snapshots_.end())
            return;
        if (it->second.children.empty()) {
            ids.push_back(node_id);
            return;
        }
        for (const core::NodeId child_id : it->second.children)
            collectCheckboxSelectionIds(child_id, ids);
    }

    void SceneGraphElement::toggleCheckboxSelection(const core::NodeId node_id) {
        auto* scene_manager = services().sceneOrNull();
        if (!scene_manager)
            return;

        std::vector<core::NodeId> affected;
        collectCheckboxSelectionIds(node_id, affected);
        if (affected.empty())
            return;

        const bool all_checked = checkboxState(node_id).first;
        if (all_checked) {
            for (const core::NodeId id : affected)
                selected_ids_.erase(id);
        } else {
            selected_ids_.insert(affected.begin(), affected.end());
        }
        scene_manager->selectNodesById(
            std::vector<core::NodeId>(selected_ids_.begin(), selected_ids_.end()));
        click_anchor_id_ = node_id;
        keyboard_cursor_id_ = node_id;
        markStateDirty();
    }

    void SceneGraphElement::collectHierarchyIds(
        const core::NodeId node_id,
        std::unordered_set<core::NodeId>& ids) const {
        const auto it = node_snapshots_.find(node_id);
        if (it == node_snapshots_.end() || !ids.insert(node_id).second)
            return;
        for (const core::NodeId child_id : it->second.children)
            collectHierarchyIds(child_id, ids);
    }

    void SceneGraphElement::selectHierarchyFromSelection() {
        auto* scene_manager = services().sceneOrNull();
        if (!scene_manager || selected_ids_.empty())
            return;

        std::unordered_set<core::NodeId> hierarchy_ids;
        for (const core::NodeId id : selected_ids_)
            collectHierarchyIds(id, hierarchy_ids);
        selected_ids_ = std::move(hierarchy_ids);
        scene_manager->selectNodesById(
            std::vector<core::NodeId>(selected_ids_.begin(), selected_ids_.end()));
        markStateDirty();
    }

    void SceneGraphElement::selectHierarchy(const core::NodeId node_id) {
        auto* scene_manager = services().sceneOrNull();
        if (!scene_manager || !node_snapshots_.contains(node_id))
            return;

        std::unordered_set<core::NodeId> hierarchy_ids;
        collectHierarchyIds(node_id, hierarchy_ids);
        bool all_selected = true;
        for (const core::NodeId id : hierarchy_ids)
            all_selected = all_selected && selected_ids_.contains(id);
        if (all_selected) {
            for (const core::NodeId id : hierarchy_ids)
                selected_ids_.erase(id);
        } else {
            selected_ids_.insert(hierarchy_ids.begin(), hierarchy_ids.end());
        }
        scene_manager->selectNodesById(
            std::vector<core::NodeId>(selected_ids_.begin(), selected_ids_.end()));
        click_anchor_id_ = node_id;
        keyboard_cursor_id_ = node_id;
        markStateDirty();
    }

    bool selectAllSceneNodes(SceneManager& manager) {
        const auto nodes = manager.getScene().getNodes();
        if (nodes.empty())
            return false;
        std::vector<core::NodeId> ids;
        ids.reserve(nodes.size());
        for (const auto* node : nodes)
            ids.push_back(node->id);
        manager.selectNodesById(ids);
        return true;
    }

    bool SceneGraphElement::selectAllIfFocused() {
        auto* manager = services().sceneOrNull();
        if (!IsPseudoClassSet("focus") || !manager || !selectAllSceneNodes(*manager))
            return false;
        syncSelectionFromScene(manager->getScene(), manager);
        return true;
    }

    bool SceneGraphElement::toggleSelectedVisibilityIfFocused() {
        auto* manager = services().sceneOrNull();
        if (!IsPseudoClassSet("focus") || !manager || !setSceneSelectionVisibility(*manager))
            return false;
        tree_rebuild_needed_ = true;
        markStateDirty();
        return true;
    }

    bool SceneGraphElement::toggleSelectedTrainingIfFocused() {
        auto* manager = services().sceneOrNull();
        if (!IsPseudoClassSet("focus") || !manager || !setSceneSelectionTraining(*manager))
            return false;
        tree_rebuild_needed_ = true;
        markStateDirty();
        return true;
    }

    void SceneGraphElement::setSelectionMarkersVisible(const bool visible) {
        if (selection_markers_visible_ == visible)
            return;
        selection_markers_visible_ = visible;
        tree_rebuild_needed_ = true;
        markStateDirty();
    }

    void SceneGraphElement::handlePrimaryClick(const core::NodeId node_id) {
        auto* scene_manager = services().sceneOrNull();
        auto* scene = scene_manager ? &scene_manager->getScene() : nullptr;
        if (!scene)
            return;
        if (const auto* view = findVirtualCameraView(node_id)) {
            keyboard_cursor_id_ = node_id;
            selected_ids_.clear();
            selected_ids_.insert(node_id);
            click_anchor_id_ = node_id;
            scene_manager->selectNode(view->parent_id);
            last_selection_generation_ = scene_manager->selectionState().generation();
            if (camera_preview_navigation_active_ &&
                PanelRegistry::instance().is_panel_enabled("lfs.image_preview")) {
                cmd::OpenCameraPreview{.cam_id = view->camera_uid, .view_index = view->view_index}.emit();
            }
            markStateDirty();
            return;
        }
        if (!node_snapshots_.contains(node_id))
            return;

        const bool ctrl = ctrlDown();
        const bool shift = shiftDown();
        keyboard_cursor_id_ = node_id;

        if (ctrl && shift) {
            selectHierarchy(node_id);
            return;
        }
        if (shift && click_anchor_id_ != core::NULL_NODE) {
            const auto range_ids = rangeSelectionIds(click_anchor_id_, node_id);
            selected_ids_.clear();
            selected_ids_.insert(range_ids.begin(), range_ids.end());
            scene_manager->selectNodesById(range_ids);
        } else if (ctrl) {
            if (selected_ids_.contains(node_id)) {
                selected_ids_.erase(node_id);
                scene_manager->selectNodesById(std::vector<core::NodeId>(selected_ids_.begin(), selected_ids_.end()));
            } else {
                scene_manager->addToSelection(node_id);
                selected_ids_.insert(node_id);
            }
            click_anchor_id_ = node_id;
        } else {
            if (selected_ids_.size() == 1 && selected_ids_.contains(node_id))
                return;
            scene_manager->selectNode(node_id);
            selected_ids_.clear();
            selected_ids_.insert(node_id);
            click_anchor_id_ = node_id;
        }
        markStateDirty();
    }

    bool SceneGraphElement::selectionContainsOnlyCamerasInGroup(const core::NodeId node_id) const {
        const auto group = node_snapshots_.find(node_id);
        if (group == node_snapshots_.end() || group->second.type != core::NodeType::CAMERA_GROUP || selected_ids_.empty())
            return false;

        return std::ranges::all_of(selected_ids_, [this, node_id](const core::NodeId id) {
            const auto selected = node_snapshots_.find(id);
            return selected != node_snapshots_.end() && selected->second.type == core::NodeType::CAMERA &&
                   selected->second.parent_id == node_id;
        });
    }

    void SceneGraphElement::handleSecondaryClick(const core::NodeId node_id,
                                                 const float mouse_x,
                                                 const float mouse_y) {
        auto* scene_manager = services().sceneOrNull();
        if (!scene_manager)
            return;
        if (const auto* view = findVirtualCameraView(node_id)) {
            focusTree();
            selected_ids_.clear();
            selected_ids_.insert(node_id);
            click_anchor_id_ = node_id;
            keyboard_cursor_id_ = node_id;
            scene_manager->selectNode(view->parent_id);
            last_selection_generation_ = scene_manager->selectionState().generation();
            markStateDirty();
            showContextMenu(node_id, mouse_x, mouse_y);
            return;
        }
        if (!node_snapshots_.contains(node_id))
            return;

        focusTree();
        if (!selected_ids_.contains(node_id) && !selectionContainsOnlyCamerasInGroup(node_id)) {
            scene_manager->selectNode(node_id);
            selected_ids_.clear();
            selected_ids_.insert(node_id);
            click_anchor_id_ = node_id;
            markStateDirty();
        }
        showContextMenu(node_id, mouse_x, mouse_y);
    }

    bool SceneGraphElement::activateNode(const core::NodeId node_id) {
        auto* scene_manager = services().sceneOrNull();
        const auto* scene = scene_manager ? &scene_manager->getScene() : nullptr;
        if (!scene)
            return false;

        if (const auto* view = findVirtualCameraView(node_id)) {
            camera_preview_navigation_active_ = true;
            cmd::OpenCameraPreview{.cam_id = view->camera_uid, .view_index = view->view_index}.emit();
            return true;
        }

        const auto* node = scene->getNodeById(node_id);
        if (!node)
            return false;

        if (node->type == core::NodeType::CAMERA) {
            camera_preview_navigation_active_ = true;
            cmd::OpenCameraPreview{.cam_id = node->camera_uid}.emit();
            return true;
        }
        if (node->type == core::NodeType::KEYFRAME && node->keyframe) {
            camera_preview_navigation_active_ = false;
            cmd::SequencerGoToKeyframe{.keyframe_index = node->keyframe->keyframe_index}.emit();
            return true;
        }
        return false;
    }

    std::vector<core::NodeId> SceneGraphElement::rangeSelectionIds(const core::NodeId a,
                                                                   const core::NodeId b) const {
        const auto ita = flat_index_by_id_.find(a);
        const auto itb = flat_index_by_id_.find(b);
        if (ita == flat_index_by_id_.end() || itb == flat_index_by_id_.end()) {
            return node_snapshots_.contains(b) ? std::vector<core::NodeId>{b}
                                               : std::vector<core::NodeId>{};
        }

        const size_t lo = std::min(ita->second, itb->second);
        const size_t hi = std::max(ita->second, itb->second);
        std::vector<core::NodeId> ids;
        ids.reserve(hi - lo + 1);
        for (size_t i = lo; i <= hi; ++i) {
            const core::NodeId id = flat_rows_[i].id;
            if (node_snapshots_.contains(id))
                ids.push_back(id);
        }
        return ids;
    }

    core::NodeId SceneGraphElement::selectionCursor() const {
        if (keyboard_cursor_id_ != core::NULL_NODE &&
            flat_index_by_id_.contains(keyboard_cursor_id_))
            return keyboard_cursor_id_;
        if (click_anchor_id_ != core::NULL_NODE && selected_ids_.contains(click_anchor_id_))
            return click_anchor_id_;
        for (const FlatRow& row : flat_rows_) {
            if (selected_ids_.contains(row.id))
                return row.id;
        }
        return core::NULL_NODE;
    }

    bool SceneGraphElement::moveSelectionCursor(const int delta,
                                                const bool extend,
                                                const bool toggle) {
        auto* scene_manager = services().sceneOrNull();
        if (!scene_manager || flat_rows_.empty())
            return false;

        const core::NodeId current = selectionCursor();
        size_t target_index = 0;
        if (current == core::NULL_NODE) {
            target_index = delta > 0 ? 0 : flat_rows_.size() - 1;
        } else {
            const size_t index = flat_index_by_id_.contains(current) ? flat_index_by_id_.at(current) : 0;
            target_index = static_cast<size_t>(std::clamp<int>(
                static_cast<int>(index) + delta, 0, static_cast<int>(flat_rows_.size()) - 1));
        }
        return selectKeyboardRow(target_index, extend, toggle);
    }

    bool SceneGraphElement::selectKeyboardRow(const size_t target_index,
                                              const bool extend,
                                              const bool toggle) {
        auto* scene_manager = services().sceneOrNull();
        if (!scene_manager || target_index >= flat_rows_.size())
            return false;

        const core::NodeId current = selectionCursor();
        const core::NodeId target = flat_rows_[target_index].id;

        if (const auto* view = findVirtualCameraView(target)) {
            scene_manager->selectNode(view->parent_id);
            last_selection_generation_ = scene_manager->selectionState().generation();
            selected_ids_.clear();
            selected_ids_.insert(target);
            click_anchor_id_ = target;
            keyboard_cursor_id_ = target;
            if (camera_preview_navigation_active_ &&
                PanelRegistry::instance().is_panel_enabled("lfs.image_preview")) {
                cmd::OpenCameraPreview{.cam_id = view->camera_uid, .view_index = view->view_index}.emit();
            } else {
                camera_preview_navigation_active_ = false;
            }
            scrollNodeIntoView(target);
            markStateDirty();
            return true;
        }

        if (extend) {
            const core::NodeId anchor = click_anchor_id_ != core::NULL_NODE
                                            ? click_anchor_id_
                                            : (current != core::NULL_NODE ? current : target);
            click_anchor_id_ = anchor;
            scene_manager->selectNodesById(rangeSelectionIds(anchor, target));
            selected_ids_.clear();
            const auto lo = flat_index_by_id_.find(anchor);
            const auto hi = flat_index_by_id_.find(target);
            if (lo != flat_index_by_id_.end() && hi != flat_index_by_id_.end()) {
                const size_t start = std::min(lo->second, hi->second);
                const size_t end = std::max(lo->second, hi->second);
                for (size_t i = start; i <= end; ++i)
                    selected_ids_.insert(flat_rows_[i].id);
            } else {
                selected_ids_.insert(target);
            }
        } else if (toggle) {
            const core::NodeId toggled = current != core::NULL_NODE ? current : target;
            if (selected_ids_.contains(toggled))
                selected_ids_.erase(toggled);
            else
                selected_ids_.insert(toggled);
            scene_manager->selectNodesById(
                std::vector<core::NodeId>(selected_ids_.begin(), selected_ids_.end()));
        } else {
            scene_manager->selectNode(target);
            selected_ids_.clear();
            selected_ids_.insert(target);
            click_anchor_id_ = target;
        }
        keyboard_cursor_id_ = target;
        if (camera_preview_navigation_active_ &&
            PanelRegistry::instance().is_panel_enabled("lfs.image_preview")) {
            const auto* node = scene_manager->getScene().getNodeById(target);
            if (node && node->type == core::NodeType::CAMERA)
                cmd::OpenCameraPreview{.cam_id = node->camera_uid}.emit();
        } else {
            camera_preview_navigation_active_ = false;
        }
        scrollNodeIntoView(target);
        markStateDirty();
        return true;
    }

    bool SceneGraphElement::isTextInputTarget(Rml::Element* target) const {
        return target && target->GetTagName() == "input";
    }

    bool SceneGraphElement::isModelsHeaderTarget(Rml::Element* target) const {
        if (!target)
            return false;
        if (target == header_el_ || target == header_arrow_el_ || target == header_label_el_)
            return true;
        return target->GetAttribute<Rml::String>("data-role", "") == "models-header";
    }

    SceneGraphElement::RowSlot* SceneGraphElement::rowSlotFromTarget(Rml::Element* target) {
        while (target && target != this) {
            const auto value = target->GetAttribute<Rml::String>("data-node-id", "");
            if (!value.empty()) {
                core::NodeId node_id = core::NULL_NODE;
                if (parseNodeId(value, node_id)) {
                    for (RowSlot& slot : row_slots_) {
                        if (slot.visible && slot.bound_id == node_id)
                            return &slot;
                    }
                }
            }
            target = target->GetParentNode();
        }
        return nullptr;
    }

    const SceneGraphElement::RowSlot* SceneGraphElement::rowSlotFromTarget(Rml::Element* target) const {
        return const_cast<SceneGraphElement*>(this)->rowSlotFromTarget(target);
    }

    core::NodeId SceneGraphElement::nodeIdFromTarget(Rml::Element* target) const {
        if (const RowSlot* slot = rowSlotFromTarget(target))
            return slot->bound_id;
        return core::NULL_NODE;
    }

    void SceneGraphElement::toggleExpand(const core::NodeId node_id) {
        if (!node_snapshots_.contains(node_id))
            return;
        if (collapsed_ids_.contains(node_id))
            collapsed_ids_.erase(node_id);
        else
            collapsed_ids_.insert(node_id);
        tree_rebuild_needed_ = true;
        markStateDirty();
        if (auto* const viewer = lfs::python::get_visualizer()) {
            viewer->projectMarkSessionChapterCommitted("GUIL");
        }
    }

    void SceneGraphElement::toggleModelsSection() {}

    bool SceneGraphElement::isValidDropContainer(const core::NodeId container_id) const {
        if (drag_source_id_ == core::NULL_NODE || drag_node_ids_.empty())
            return false;
        if (container_id != core::NULL_NODE) {
            const auto it = node_snapshots_.find(container_id);
            if (it == node_snapshots_.end() || it->second.type != core::NodeType::GROUP)
                return false;
        }
        for (const core::NodeId source_id : drag_node_ids_) {
            const auto source = node_snapshots_.find(source_id);
            if (source == node_snapshots_.end() || source->second.locked)
                return false;
            const auto parent = node_snapshots_.find(source->second.parent_id);
            if (parent != node_snapshots_.end() && parent->second.type == core::NodeType::DATASET)
                return false;
            core::NodeId walk = container_id;
            while (walk != core::NULL_NODE) {
                if (walk == source_id)
                    return false;
                const auto it = node_snapshots_.find(walk);
                if (it == node_snapshots_.end())
                    break;
                walk = it->second.parent_id;
            }
        }
        return true;
    }

    std::vector<core::NodeId> SceneGraphElement::selectedDraggableNodeIds() const {
        std::vector<core::NodeId> result;
        for (const auto& row : flat_rows_) {
            if (!selected_ids_.contains(row.id) || !row.draggable || node_snapshots_.at(row.id).locked)
                continue;
            bool covered_by_selected_ancestor = false;
            for (core::NodeId parent = node_snapshots_.at(row.id).parent_id;
                 parent != core::NULL_NODE;) {
                if (selected_ids_.contains(parent)) {
                    covered_by_selected_ancestor = true;
                    break;
                }
                const auto parent_it = node_snapshots_.find(parent);
                if (parent_it == node_snapshots_.end())
                    break;
                parent = parent_it->second.parent_id;
            }
            if (!covered_by_selected_ancestor)
                result.push_back(row.id);
        }
        return result;
    }

    std::vector<core::NodeId> SceneGraphElement::draggedNodeIds() const {
        const auto source = node_snapshots_.find(drag_source_id_);
        if (source != node_snapshots_.end() && source->second.type == core::NodeType::GROUP && source->second.locked)
            return {drag_source_id_};
        if (source != node_snapshots_.end() && source->second.type == core::NodeType::SPLAT) {
            if (selected_ids_.contains(drag_source_id_)) {
                std::vector<core::NodeId> splats;
                bool all_splats = true;
                for (const auto& row : flat_rows_) {
                    if (!selected_ids_.contains(row.id))
                        continue;
                    if (row.type != core::NodeType::SPLAT) {
                        all_splats = false;
                        break;
                    }
                    splats.push_back(row.id);
                }
                if (all_splats && !splats.empty())
                    return splats;
            }
            if (source->second.locked)
                return {drag_source_id_};
        }
        if (drag_source_id_ == core::NULL_NODE)
            return {};
        if (selected_ids_.contains(drag_source_id_)) {
            auto result = selectedDraggableNodeIds();
            if (!result.empty())
                return result;
        }
        return {drag_source_id_};
    }

    int SceneGraphElement::siblingIndexOf(const core::NodeId node_id) const {
        const auto snap_it = node_snapshots_.find(node_id);
        if (snap_it == node_snapshots_.end())
            return 0;
        if (snap_it->second.parent_id == core::NULL_NODE) {
            const auto it = std::find(root_ids_.begin(), root_ids_.end(), node_id);
            return it != root_ids_.end() ? static_cast<int>(std::distance(root_ids_.begin(), it)) : 0;
        }
        const auto parent_it = node_snapshots_.find(snap_it->second.parent_id);
        if (parent_it == node_snapshots_.end())
            return 0;
        const auto& siblings = parent_it->second.children;
        const auto it = std::find(siblings.begin(), siblings.end(), node_id);
        return it != siblings.end() ? static_cast<int>(std::distance(siblings.begin(), it)) : 0;
    }

    void SceneGraphElement::clearDropState() {
        drop_parent_id_ = core::NULL_NODE;
        drop_index_ = -1;
        drop_valid_ = false;
        if (drop_into_group_id_ != core::NULL_NODE) {
            drop_into_group_id_ = core::NULL_NODE;
            markStateDirty();
        }
        if (insertion_line_)
            setCachedProperty(insertion_line_, "display", "none");
        if (drag_ghost_)
            setCachedClass(drag_ghost_, "invalid", false);
    }

    void SceneGraphElement::updateDropTarget(RowSlot* const hovered_slot,
                                             const core::NodeId hovered_id,
                                             const float mouse_y,
                                             const bool allow_empty_root_end) {
        if (drag_source_id_ == core::NULL_NODE || drag_node_ids_.empty()) {
            clearDropState();
            return;
        }

        drag_hovered_id_ = hovered_slot ? hovered_id : core::NULL_NODE;
        updateDragAutoExpand(drag_hovered_id_);

        const auto reject = [&] {
            clearDropState();
            if (drag_ghost_)
                setCachedClass(drag_ghost_, "invalid", true);
        };

        core::NodeId parent = core::NULL_NODE;
        int index = -1;
        core::NodeId into_group = core::NULL_NODE;
        bool show_line = false;
        int line_top_dp = 0;
        int line_left_dp = 4;

        const float row_h = kRowHeightDp * currentDpRatio(this);
        bool empty_root_zone = allow_empty_root_end &&
                               (hovered_id == core::NULL_NODE || !hovered_slot);
        if (empty_root_zone && row_h > 0.0f) {
            float last_bound_bottom = -std::numeric_limits<float>::infinity();
            size_t last_bound_index = 0;
            for (const auto& slot : row_slots_) {
                if (!slot.visible || slot.bound_id == core::NULL_NODE)
                    continue;
                const auto flat_it = flat_index_by_id_.find(slot.bound_id);
                if (flat_it == flat_index_by_id_.end())
                    continue;
                const float top = slot.root->GetAbsoluteOffset(Rml::BoxArea::Border).y;
                if (top + row_h > last_bound_bottom) {
                    last_bound_bottom = top + row_h;
                    last_bound_index = flat_it->second;
                }
            }
            empty_root_zone = mouse_y >= last_bound_bottom &&
                              last_bound_index == (flat_rows_.empty() ? 0 : flat_rows_.size() - 1);
        }

        if (!allow_empty_root_end && (!hovered_slot || hovered_id == core::NULL_NODE)) {
            clearDropState();
            return;
        }

        if (empty_root_zone) {
            const auto computation = computeDropTarget(
                flat_rows_.size(), 0, 1.0f, false, flat_rows_.size());
            show_line = computation.show_line;
            index = -1;
            line_top_dp = computation.line_top_dp;
        } else {
            const auto snap_it = node_snapshots_.find(hovered_id);
            const auto flat_it = flat_index_by_id_.find(hovered_id);
            if (snap_it == node_snapshots_.end() || flat_it == flat_index_by_id_.end()) {
                reject();
                return;
            }
            const size_t fidx = flat_it->second;
            const int depth = fidx < flat_rows_.size() ? flat_rows_[fidx].depth : 0;
            const float top = hovered_slot->root->GetAbsoluteOffset(Rml::BoxArea::Border).y;
            const float rel = row_h > 0.0f ? (mouse_y - top) / row_h : 0.5f;
            const bool is_group = snap_it->second.type == core::NodeType::GROUP;
            const auto computation = computeDropTarget(fidx, depth, rel, is_group, flat_rows_.size());
            if (insertion_line_)
                assert(insertion_line_->GetParentNode() == hovered_slot->root->GetParentNode());
            if (is_group && computation.into_group) {
                into_group = hovered_id;
                parent = hovered_id;
            } else {
                parent = snap_it->second.parent_id;
                index = siblingIndexOf(hovered_id) +
                        (computation.index > static_cast<int>(fidx) ? 1 : 0);
                show_line = computation.show_line;
                line_left_dp = computation.line_left_dp;
                // Rows and the line share the content element as their
                // containing block. Use the same flat-row boundary that
                // positions the rows instead of recomputing an absolute
                // offset, which can be negative at the top edge.
                line_top_dp = computation.line_top_dp;
            }
            if (!snap_it->second.draggable) {
                reject();
                return;
            }
            if (hovered_id == drag_source_id_) {
                reject();
                return;
            }
        }

        const core::NodeId container = into_group != core::NULL_NODE ? into_group : parent;
        if (!isValidDropContainer(container)) {
            reject();
            return;
        }

        drop_parent_id_ = parent;
        drop_index_ = index;
        drop_valid_ = true;

        if (drop_into_group_id_ != into_group) {
            drop_into_group_id_ = into_group;
            markStateDirty();
        }

        if (insertion_line_) {
            if (show_line) {
                setCachedProperty(insertion_line_, "display", "block");
                setCachedProperty(insertion_line_, "top", formatDp(line_top_dp));
                setCachedProperty(insertion_line_, "left", formatDp(line_left_dp));
            } else {
                setCachedProperty(insertion_line_, "display", "none");
            }
        }
    }

    void SceneGraphElement::commitDrop() {
        dropped_into_auto_expanded_group_id_ =
            drop_valid_ && drop_parent_id_ == auto_expanded_group_id_
                ? auto_expanded_group_id_
                : core::NULL_NODE;
        if (drop_valid_ && drag_source_id_ != core::NULL_NODE) {
            just_moved_ids_.clear();
            for (const auto id : drag_node_ids_)
                just_moved_ids_.insert(id);
            just_moved_deadline_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
            if (drag_node_ids_.size() == 1) {
                cmd::MoveNodeById{
                    .node_id = static_cast<int32_t>(drag_node_ids_.front()),
                    .new_parent_id = static_cast<int32_t>(drop_parent_id_),
                    .index = drop_index_}
                    .emit();
            } else {
                std::vector<int32_t> ids;
                ids.reserve(drag_node_ids_.size());
                for (const auto id : drag_node_ids_)
                    ids.push_back(static_cast<int32_t>(id));
                cmd::MoveNodesById{
                    .node_ids = std::move(ids),
                    .new_parent_id = static_cast<int32_t>(drop_parent_id_),
                    .index = drop_index_}
                    .emit();
            }
        }
        drag_source_id_ = core::NULL_NODE;
        drag_node_ids_.clear();
        clearDropState();
        markStateDirty();
    }

    void SceneGraphElement::showDragGhost(const core::NodeId node_id, const float mouse_x, const float mouse_y) {
        if (!drag_ghost_ || node_id == core::NULL_NODE)
            return;
        const auto it = node_snapshots_.find(node_id);
        if (it == node_snapshots_.end())
            return;
        setCachedAttribute(drag_ghost_icon_, "sprite",
                           typeIconSprite(it->second.type, it->second.temporal_dataset || it->second.temporal_splat));
        setCachedInnerRml(drag_ghost_name_, encode(it->second.name));
        setCachedProperty(drag_ghost_badge_, "display", drag_node_ids_.size() > 1 ? "inline" : "none");
        setCachedInnerRml(drag_ghost_badge_, drag_node_ids_.size() > 1
                                                 ? std::format("+{}", drag_node_ids_.size() - 1)
                                                 : std::string{});
        setCachedClass(drag_ghost_, "invalid", false);
        drag_ghost_->SetProperty("opacity", "0");
        drag_ghost_->SetProperty("display", "flex");
        ghost_fade_pending_ = true;
        moveDragGhost(mouse_x, mouse_y);
    }

    void SceneGraphElement::moveDragGhost(const float mouse_x, const float mouse_y) {
        if (!drag_ghost_ || !content_el_)
            return;
        const Rml::Vector2f base = content_el_->GetAbsoluteOffset(Rml::BoxArea::Border);
        drag_ghost_->SetProperty("left", std::format("{:.0f}px", mouse_x - base.x + 6.0f));
        drag_ghost_->SetProperty("top", std::format("{:.0f}px", mouse_y - base.y + 6.0f));
    }

    void SceneGraphElement::hideDragGhost() {
        if (drag_ghost_) {
            drag_ghost_->SetProperty("display", "none");
            drag_ghost_->SetProperty("opacity", "0");
        }
        ghost_fade_pending_ = false;
    }

    void SceneGraphElement::updateDragAutoExpand(const core::NodeId hovered_id) {
        if (drag_source_id_ == core::NULL_NODE || hovered_id == core::NULL_NODE) {
            if (auto_expand_hovered_group_id_ != auto_expanded_group_id_)
                auto_expand_hovered_group_id_ = core::NULL_NODE;
            auto_expand_deadline_ = {};
            return;
        }
        const auto it = node_snapshots_.find(hovered_id);
        if (it == node_snapshots_.end() || it->second.type != core::NodeType::GROUP ||
            !it->second.has_children || !collapsed_ids_.contains(hovered_id)) {
            if (auto_expand_hovered_group_id_ != auto_expanded_group_id_)
                auto_expand_hovered_group_id_ = core::NULL_NODE;
            auto_expand_deadline_ = {};
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (auto_expand_hovered_group_id_ != hovered_id) {
            auto_expand_hovered_group_id_ = hovered_id;
            auto_expand_deadline_ = now + std::chrono::milliseconds(500);
        } else if (auto_expand_deadline_ != std::chrono::steady_clock::time_point{} &&
                   now >= auto_expand_deadline_) {
            auto_expanded_group_id_ = hovered_id;
            toggleExpand(hovered_id);
            auto_expand_deadline_ = {};
        }
    }

    void SceneGraphElement::updateDragAutoScroll(const float mouse_y) {
        if (drag_source_id_ == core::NULL_NODE)
            return;
        const Rml::Vector2f tree_top = GetAbsoluteOffset(Rml::BoxArea::Border);
        const float ratio = currentDpRatio(this);
        const float edge = 24.0f * ratio;
        const float top_distance = mouse_y - tree_top.y;
        const float bottom_distance = tree_top.y + GetClientHeight() - mouse_y;
        float speed_dp = 0.0f;
        float direction = 0.0f;
        if (top_distance >= 0.0f && top_distance < edge) {
            speed_dp = 400.0f * (1.0f - top_distance / edge);
            direction = -1.0f;
        } else if (bottom_distance >= 0.0f && bottom_distance < edge) {
            speed_dp = 400.0f * (1.0f - bottom_distance / edge);
            direction = 1.0f;
        }
        if (direction == 0.0f)
            return;

        const auto now = std::chrono::steady_clock::now();
        if (last_drag_scroll_time_ == std::chrono::steady_clock::time_point{}) {
            last_drag_scroll_time_ = now;
            return;
        }
        const float elapsed = std::chrono::duration<float>(now - last_drag_scroll_time_).count();
        last_drag_scroll_time_ = now;
        const float max_scroll = std::max(0.0f, GetScrollHeight() - GetClientHeight());
        const float next = std::clamp(GetScrollTop() + direction * speed_dp * ratio * elapsed,
                                      0.0f, max_scroll);
        if (std::abs(next - GetScrollTop()) < 0.01f)
            return;
        SetScrollTop(next);
        syncVisibleRows(true);
    }

    void SceneGraphElement::cancelDrag() {
        if (drag_payload_token_ != 0) {
            if (auto* const gui = services().guiOrNull()) {
                gui->rmluiManager().cancelDragPayload(drag_payload_token_);
            }
            drag_payload_token_ = 0;
        }
        drag_cancelled_ = true;
        drag_source_id_ = core::NULL_NODE;
        drag_node_ids_.clear();
        drag_hovered_id_ = core::NULL_NODE;
        clearDropState();
        hideDragGhost();
        auto_expand_deadline_ = {};
        auto_expand_hovered_group_id_ = core::NULL_NODE;
        dropped_into_auto_expanded_group_id_ = core::NULL_NODE;
        markStateDirty();
    }

    SceneGraphElement::SelectionActionState SceneGraphElement::selectionActionState() const {
        SelectionActionState state;
        state.count = selected_ids_.size();
        if (selected_ids_.empty())
            return state;

        state.all_visible = true;
        state.all_training_enabled = true;
        state.all_delete_enabled = true;
        bool all_keyframes = true;
        for (const core::NodeId id : selected_ids_) {
            const auto it = node_snapshots_.find(id);
            if (it == node_snapshots_.end()) {
                state.all_visible = false;
                state.all_delete_enabled = false;
                all_keyframes = false;
                continue;
            }
            const NodeSnapshot& node = it->second;
            all_keyframes = all_keyframes && node.type == core::NodeType::KEYFRAME && !node.locked;
            if (!node.temporal_observation) {
                state.all_visible &= node.visible;
                state.any_visible |= node.visible;
            }
            if (node.can_toggle_training) {
                state.has_training_targets = true;
                state.all_training_enabled &= node.training_enabled;
                state.any_training_enabled |= node.training_enabled || node.training_mixed;
            }
            state.all_delete_enabled = state.all_delete_enabled && node.delete_enabled;
        }
        state.all_training_enabled &= state.has_training_targets;
        state.all_delete_enabled = state.all_delete_enabled || all_keyframes;
        return state;
    }

    bool setSceneSelectionVisibility(SceneManager& manager, const std::optional<bool> requested) {
        const auto& scene = manager.getScene();
        const auto ids = manager.getSelectedNodeIds();
        auto* rendering = services().renderingOrNull();
        std::unordered_map<core::NodeId, bool> temporal_datasets;
        bool update_frustums = false;
        bool all_visible = true;
        std::vector<core::NodeId> targets;
        for (const auto id : ids) {
            const auto* node = scene.getNodeById(id);
            if (!node || (node->camera && node->camera->capture_seconds()))
                continue;
            const auto* parent = node->type == core::NodeType::CAMERA_GROUP ? scene.getNodeById(node->parent_id) : nullptr;
            bool temporal_group = false;
            if (parent && parent->type == core::NodeType::DATASET) {
                const auto [it, inserted] = temporal_datasets.try_emplace(parent->id);
                if (inserted)
                    it->second = isTemporalDataset(scene, *parent);
                temporal_group = it->second;
            }
            if (controlsFrustums(scene, *node, temporal_group)) {
                update_frustums = true;
            } else {
                all_visible &= static_cast<bool>(node->visible);
                targets.push_back(id);
            }
        }
        if (update_frustums && rendering)
            all_visible &= rendering->getSettings().show_camera_frustums;
        const bool visible = requested.value_or(!all_visible);
        for (const auto id : targets) {
            if (const auto* node = scene.getNodeById(id); node && node->visible != visible)
                manager.setNodeVisibility(id, visible);
        }
        if (update_frustums && rendering) {
            auto settings = rendering->getSettings();
            if (settings.show_camera_frustums != visible) {
                settings.show_camera_frustums = visible;
                rendering->updateSettings(settings);
                if (auto* const viewer = lfs::python::get_visualizer())
                    viewer->projectMarkSessionChapterCommitted("VIEW");
            }
        }
        return !targets.empty() || update_frustums;
    }

    void SceneGraphElement::setSelectedVisibility(const bool visible) {
        if (auto* manager = services().sceneOrNull())
            setSceneSelectionVisibility(*manager, visible);
        tree_rebuild_needed_ = true;
        markStateDirty();
    }

    void SceneGraphElement::setSelectedTrainingEnabled(const bool enabled) {
        toggleSelectedTraining(enabled);
        tree_rebuild_needed_ = true;
        markStateDirty();
    }

    void SceneGraphElement::requestDeleteSelection() {
        if (selected_ids_.empty())
            return;

        std::vector<core::NodeId> node_ids;
        node_ids.reserve(selected_ids_.size());
        for (const core::NodeId id : selected_ids_) {
            const auto it = node_snapshots_.find(id);
            if (it == node_snapshots_.end())
                continue;

            bool covered_by_selected_ancestor = false;
            for (core::NodeId parent_id = it->second.parent_id;
                 parent_id != core::NULL_NODE;) {
                if (selected_ids_.contains(parent_id)) {
                    covered_by_selected_ancestor = true;
                    break;
                }
                const auto parent_it = node_snapshots_.find(parent_id);
                if (parent_it == node_snapshots_.end())
                    break;
                parent_id = parent_it->second.parent_id;
            }
            if (!covered_by_selected_ancestor)
                node_ids.push_back(id);
        }
        requestDeleteNodes(node_ids);
    }

    void SceneGraphElement::clearSelectedNodes() {
        if (selected_ids_.empty())
            return;
        if (auto* scene_manager = services().sceneOrNull())
            scene_manager->clearSelection();
        selected_ids_.clear();
        click_anchor_id_ = core::NULL_NODE;
        markStateDirty();
    }

    void SceneGraphElement::requestDeleteNodes(const std::vector<core::NodeId>& node_ids) {
        auto* gui = services().guiOrNull();
        auto* scene_manager = services().sceneOrNull();
        if (!gui || !scene_manager || node_ids.empty())
            return;

        const auto& scene = scene_manager->getScene();
        const auto* first_node = scene.getNodeById(node_ids.front());
        if (first_node && first_node->type == core::NodeType::KEYFRAME) {
            auto& controller = gui->sequencer();
            std::vector<sequencer::KeyframeId> keyframe_ids;
            keyframe_ids.reserve(node_ids.size());
            for (const auto id : node_ids) {
                const auto* node = scene.getNodeById(id);
                if (node && static_cast<bool>(node->locked)) {
                    LOG_WARN("Scene node deletion request aborted: node is locked");
                    return;
                }
                if (!node || node->type != core::NodeType::KEYFRAME || !node->keyframe)
                    return;
                const auto* keyframe = controller.timeline().getKeyframe(node->keyframe->keyframe_index);
                if (!keyframe)
                    return;
                keyframe_ids.push_back(keyframe->id);
            }
            // Resolve stable IDs before deletion shifts indices and rebuilds scene nodes.
            controller.removeKeyframesById(keyframe_ids);
            return;
        }
        std::vector<core::Uuid> node_uuids;
        node_uuids.reserve(node_ids.size());
        std::string single_name;
        for (const core::NodeId node_id : node_ids) {
            const auto snapshot_it = node_snapshots_.find(node_id);
            const auto* node = scene.getNodeById(node_id);
            if (node && static_cast<bool>(node->locked)) {
                LOG_WARN("Scene node deletion request aborted: node is locked");
                return;
            }
            if (!node || snapshot_it == node_snapshots_.end() || !snapshot_it->second.delete_enabled) {
                LOG_WARN("Scene node deletion request aborted: the complete selection is no longer removable");
                return;
            }
            if (const auto result = scene_manager->canRemoveNode(node_id); !result) {
                LOG_WARN("Scene node deletion request aborted: {}", result.error());
                return;
            }
            node_uuids.push_back(node->uuid);
            if (single_name.empty())
                single_name = node->name;
        }
        if (node_uuids.empty())
            return;

        const std::string delete_button = tr(string_keys::Scene::DELETE_ITEM);
        lfs::core::ModalRequest request;
        request.title = tr(string_keys::Scene::DELETE_CONFIRMATION_TITLE);
        request.style = lfs::core::ModalStyle::Warning;
        request.width_dp = 440;
        const std::string message = node_uuids.size() == 1
                                        ? LOCF(string_keys::Scene::DELETE_CONFIRMATION_SINGLE, single_name)
                                        : LOCF(string_keys::Scene::DELETE_CONFIRMATION_MULTIPLE, lfs::core::format_count(node_uuids.size()));
        request.body_rml = encode(message);
        request.buttons = {
            {tr(string_keys::Common::CANCEL), "secondary"},
            {delete_button, "warning"},
        };
        request.on_result = [node_uuids = std::move(node_uuids), delete_button](
                                const lfs::core::ModalResult& result) {
            if (result.button_label != delete_button)
                return;
            auto* live_manager = services().sceneOrNull();
            if (!live_manager)
                return;
            auto& live_scene = live_manager->getScene();
            std::vector<core::NodeId> live_ids;
            live_ids.reserve(node_uuids.size());
            for (const core::Uuid& uuid : node_uuids) {
                const core::NodeId live_id = live_scene.getNodeIdByUuid(uuid);
                const auto* live_node = live_scene.getNodeById(live_id);
                if (!live_node) {
                    LOG_WARN("Scene node deletion aborted after confirmation: a selected node no longer exists");
                    return;
                }
                if (const auto can_remove = live_manager->canRemoveNode(live_id); !can_remove) {
                    LOG_WARN("Scene node deletion aborted after confirmation: {}", can_remove.error());
                    return;
                }
                live_ids.push_back(live_id);
            }
            if (live_ids.size() != node_uuids.size())
                return;
            if (const auto delete_result =
                    live_manager->removeNodesByIdsWithResult(live_ids, /*keep_children=*/false);
                !delete_result) {
                LOG_WARN("Scene node deletion failed after confirmation: {}", delete_result.error());
            }
        };
        gui->enqueueModal(std::move(request));
    }

    void SceneGraphElement::deleteSelectedNodes() {
        auto* scene_manager = services().sceneOrNull();
        if (!scene_manager)
            return;

        if (selected_ids_.empty())
            return;
        const std::vector<core::NodeId> ids(selected_ids_.begin(), selected_ids_.end());
        requestDeleteNodes(ids);
    }

    void SceneGraphElement::toggleChildrenTraining(const core::NodeId group_id, const bool enabled) {
        auto* scene_manager = services().sceneOrNull();
        auto* scene = scene_manager ? &scene_manager->getScene() : nullptr;
        if (!scene)
            return;
        const auto* group = scene->getNodeById(group_id);
        if (!group)
            return;
        std::unordered_set<core::NodeId> selected;
        for (const core::NodeId child_id : group->children) {
            const auto* child = scene->getNodeById(child_id);
            if (enabled && child && child->type == core::NodeType::CAMERA)
                selected.insert(child_id);
        }
        if (const auto result = scene_manager->setCameraGroupTrainingSelectionWithHistory(group_id, selected);
            !result) {
            if (auto* gui = services().guiOrNull())
                gui->enqueueToast({.title = tr("scene.camera_selection"),
                                   .message = std::string(result.error().user_message())});
        }
    }

    void SceneGraphElement::toggleSelectedTraining(const bool enabled) {
        if (auto* manager = services().sceneOrNull())
            setSceneSelectionTraining(*manager, enabled);
    }

    bool setSceneSelectionTraining(SceneManager& manager, const std::optional<bool> requested) {
        const auto& scene = manager.getScene();
        std::unordered_set<core::NodeId> cameras;
        bool includes_group = false;
        for (const auto id : manager.getSelectedNodeIds()) {
            const auto* node = scene.getNodeById(id);
            if (!node || !isTrainingTarget(scene, *node))
                continue;
            if (node->type == core::NodeType::CAMERA) {
                cameras.insert(id);
            } else {
                includes_group = true;
                for (const auto child_id : node->children) {
                    const auto* child = scene.getNodeById(child_id);
                    if (child && child->type == core::NodeType::CAMERA && child->camera && !child->isExternalPreview())
                        cameras.insert(child_id);
                }
            }
        }
        if (cameras.empty())
            return false;
        const bool enabled = requested ? *requested : !std::ranges::all_of(cameras, [&](const auto id) {
            return scene.getNodeById(id)->training_enabled;
        });
        SceneManager::CameraTrainingCommitResult result = SceneManager::CameraTrainingCommitOutcome::NoChange;
        if (!includes_group && cameras.size() == 1) {
            result = manager.setCameraTrainingEnabledWithHistory(*cameras.begin(), enabled);
        } else {
            std::vector<core::Scene::CameraTrainingFlag> flags;
            flags.reserve(cameras.size());
            for (const auto id : cameras)
                flags.push_back({.camera_id = id, .enabled = enabled});
            result = manager.setCameraTrainingFlagsWithHistory(flags);
        }
        if (!result) {
            if (auto* gui = services().guiOrNull())
                gui->enqueueToast({.title = tr("scene.camera_selection"),
                                   .message = std::string(result.error().user_message())});
        }
        return result.has_value();
    }

    void SceneGraphElement::showContextMenu(const core::NodeId node_id,
                                            const float mouse_x,
                                            const float mouse_y) {
        auto* gui = services().guiOrNull();
        auto* scene_manager = services().sceneOrNull();
        auto* scene = scene_manager ? &scene_manager->getScene() : nullptr;
        if (!gui || !scene)
            return;

        std::vector<ContextMenuItem> items;
        if (const auto* view = findVirtualCameraView(node_id)) {
            const auto* parent = scene->getNodeById(view->parent_id);
            items.push_back(makeAction(
                tr(string_keys::Scene::GO_TO_CAMERA_VIEW),
                prefixedAction(std::format("go_to_camera:{}:{}", view->camera_uid, view->view_index))));
            if (parent && !parent->image_path.empty()) {
                items.push_back(makeAction(
                    tr(string_keys::Scene::GO_TO_IMAGE),
                    prefixedAction(std::format("go_to_image:{}:{}", view->camera_uid, view->view_index))));
            }
            items.push_back(makeAction(
                tr(string_keys::Scene::OPEN_IN_GT_COMPARE),
                prefixedAction(std::format("open_in_gt_compare:{}:{}", view->camera_uid, view->view_index))));
            context_menu_node_id_ = node_id;
            gui->globalContextMenu().request(std::move(items),
                                             panel_screen_x_ + mouse_x,
                                             panel_screen_y_ + mouse_y);
            return;
        }

        const auto* node = scene->getNodeById(node_id);
        if (!node)
            return;

        const auto append_camera_group_items = [&](const core::NodeId camera_group_id,
                                                   const bool include_selected_actions) {
            if (include_selected_actions) {
                items.push_back(makeAction(tr(string_keys::Scene::ENABLE_ALL_TRAINING),
                                           prefixedAction("enable_all_selected_train")));
                items.push_back(makeAction(tr(string_keys::Scene::DISABLE_ALL_TRAINING),
                                           prefixedAction("disable_all_selected_train")));
            }
            items.push_back(makeAction(tr("scene.invert_camera_selection"),
                                       prefixedAction(std::format("invert_group_train:{}", camera_group_id)), true));
            items.push_back(makeAction(tr("scene.enable_all_cameras"),
                                       prefixedAction(std::format("enable_group_train:{}", camera_group_id))));
            items.push_back(makeAction(tr("scene.disable_all_cameras"),
                                       prefixedAction(std::format("disable_group_train:{}", camera_group_id))));
            const auto counts = scene->getCameraTrainingCounts(camera_group_id);
            const auto* const camera_group = scene->getNodeById(camera_group_id);
            const bool temporal_group = camera_group &&
                                        std::ranges::any_of(camera_group->children, [scene](const core::NodeId id) {
                                            const auto* child = scene->getNodeById(id);
                                            return child && child->camera && child->camera->capture_seconds();
                                        });
            items.push_back(makeAction(
                tr(string_keys::Scene::REMOVE_DISABLED_CAMERAS),
                prefixedAction(std::format("remove_disabled_cameras:{}", camera_group_id)),
                true, false, false, temporal_group || counts.enabled == counts.total));
            items.push_back(makeAction(tr("scene.select_random_cameras") + "...",
                                       prefixedAction(std::format("camera_selection:random:{}", camera_group_id)), true));
            items.push_back(makeAction(tr("scene.select_every_n_cameras") + "...",
                                       prefixedAction(std::format("camera_selection:every_n:{}", camera_group_id))));
            items.push_back(makeAction(tr("scene.select_distinct_cameras") + "...",
                                       prefixedAction(std::format("camera_selection:distinct:{}", camera_group_id))));
            items.push_back(makeAction(tr("scene.select_blurry_cameras") + "...",
                                       prefixedAction(std::format("camera_selection:blurry:{}", camera_group_id))));
            items.push_back(makeAction(tr("scene.select_cropbox_cameras") + "...",
                                       prefixedAction(std::format("camera_selection:cropbox_visibility:{}", camera_group_id))));
        };

        if (node->collision)
            items.push_back(makeAction(tr("export.export"), prefixedAction(std::format("export_collision:{}", node_id))));
        if (node->type == core::NodeType::SPLAT) {
            items.push_back(makeAction(tr("export.export") + "...",
                                       prefixedAction(std::format("export_splat:{}", node_id)), !items.empty()));
            if (node->model)
                items.push_back(makeAction(tr("rendering_panel.section_simplify"), prefixedAction(std::format("simplify:{}", node_id))));
        }
        if (selected_ids_.size() == 2 && selected_ids_.contains(node_id)) {
            const auto other = std::ranges::find_if(selected_ids_, [node_id](const auto id) { return id != node_id; });
            const auto* mobile = scene->getNodeById(*other);
            if (mobile && op::ModelAlignmentOperator::canBegin(*scene, *node, *mobile))
                items.push_back(makeAction(tr("align.models"), prefixedAction("align_models")));
        }
        const bool selected_cameras_in_group = selectionContainsOnlyCamerasInGroup(node_id);
        if (selected_ids_.size() > 1 && !selected_cameras_in_group) {
            items.push_back(makeAction(tr("scene.select_hierarchy"),
                                       prefixedAction("select_hierarchy")));
            const auto groupable_selection = selectedDraggableNodeIds();
            if (node_snapshots_.contains(node_id) && node_snapshots_.at(node_id).draggable &&
                groupable_selection.size() >= 2) {
                items.push_back(makeAction(tr("scene.group_selected"),
                                           prefixedAction("group_selected"), true));
            }
            if (node->type == core::NodeType::GROUP) {
                items.push_back(makeAction(
                    tr("scene.ungroup"),
                    prefixedAction(std::format("ungroup:{}", node_id)), true));
            }
            const auto selection_state = selectionActionState();
            if (selection_state.has_training_targets) {
                items.push_back(makeAction(tr(string_keys::Scene::ENABLE_ALL_TRAINING),
                                           prefixedAction("enable_all_selected_train")));
                items.push_back(makeAction(tr(string_keys::Scene::DISABLE_ALL_TRAINING),
                                           prefixedAction("disable_all_selected_train")));
            }

            if (selection_state.all_delete_enabled) {
                items.push_back(makeAction(
                    std::format("{} ({})", tr(string_keys::Scene::DELETE_ITEM), selection_state.count),
                    prefixedAction("delete_selected"),
                    !items.empty()));
            }
        } else {
            if (node_snapshots_.at(node_id).has_children) {
                items.push_back(makeAction(tr("scene.select_hierarchy"),
                                           prefixedAction("select_hierarchy")));
            }
            switch (node->type) {
            case core::NodeType::CAMERA:
                items.push_back(makeAction(
                    tr(string_keys::Scene::GO_TO_CAMERA_VIEW),
                    prefixedAction(std::format("go_to_camera:{}", node->camera_uid))));
                if (!node->image_path.empty()) {
                    items.push_back(makeAction(
                        tr(string_keys::Scene::GO_TO_IMAGE),
                        prefixedAction(std::format("go_to_image:{}", node->camera_uid))));
                }
                items.push_back(makeAction(
                    tr(string_keys::Scene::OPEN_IN_GT_COMPARE),
                    prefixedAction(std::format("open_in_gt_compare:{}", node->camera_uid))));
                if (!node->image_path.empty()) {
                    items.push_back(makeAction(
                        tr(string_keys::Scene::SHOW_IN_FILE_MANAGER),
                        prefixedAction(std::format("show_in_file_manager:{}", node_id))));
                }
                if (isTrainingTarget(*scene, *node)) {
                    items.push_back(makeAction(
                        node->training_enabled ? tr(string_keys::Scene::DISABLE_FOR_TRAINING)
                                               : tr(string_keys::Scene::ENABLE_FOR_TRAINING),
                        prefixedAction(std::format("{}:{}", node->training_enabled ? "disable_train" : "enable_train", node_id)),
                        true));
                }
                break;
            case core::NodeType::KEYFRAME:
                if (node->keyframe) {
                    items.push_back(makeAction(
                        tr(string_keys::Scene::GO_TO_KEYFRAME),
                        prefixedAction(std::format("go_to_kf:{}", node->keyframe->keyframe_index))));
                    items.push_back(makeAction(
                        tr(string_keys::Scene::UPDATE_KEYFRAME),
                        prefixedAction(std::format("update_kf:{}", node->keyframe->keyframe_index))));
                    items.push_back(makeAction(
                        tr("scene.select_in_timeline"),
                        prefixedAction(std::format("select_kf:{}", node->keyframe->keyframe_index))));
                    items.push_back(makeLabel(tr(string_keys::Scene::KEYFRAME_EASING), true));
                    static constexpr std::array easing_labels{
                        "scene.keyframe_easing.linear",
                        "scene.keyframe_easing.ease_in",
                        "scene.keyframe_easing.ease_out",
                        "scene.keyframe_easing.ease_in_out",
                    };
                    for (size_t i = 0; i < easing_labels.size(); ++i) {
                        items.push_back(makeAction(
                            tr(easing_labels[i]),
                            prefixedAction(std::format("set_easing:{}:{}", node->keyframe->keyframe_index, i)),
                            false, true, node->keyframe->easing == i));
                    }
                    items.push_back(makeAction(
                        tr(string_keys::Scene::DELETE_ITEM),
                        prefixedAction(std::format("delete:{}", node->id)),
                        true, false, false, static_cast<bool>(node->locked)));
                }
                break;
            case core::NodeType::KEYFRAME_GROUP:
                items.push_back(makeAction(
                    tr(string_keys::Scene::ADD_KEYFRAME_SCENE),
                    prefixedAction("add_kf")));
                break;
            case core::NodeType::CAMERA_GROUP:
                if (isTrainingTarget(*scene, *node)) {
                    append_camera_group_items(node_id, selected_cameras_in_group);
                }
                break;
            case core::NodeType::DATASET:
                if (scene_manager->getColmapExportSource() && !scene->getAllCamerasCached()->empty()) {
                    items.push_back(makeAction(
                        tr("export.format.colmap_sparse") + "...",
                        prefixedAction("export_colmap")));
                }
                break;
            default:
                break;
            }

            if (node->type == core::NodeType::GROUP) {
                for (const core::NodeId child_id : node->children) {
                    const auto* const child = scene->getNodeById(child_id);
                    if (!child || child->type != core::NodeType::CAMERA_GROUP || !isTrainingTarget(*scene, *child))
                        continue;
                    items.push_back(makeLabel(child->name, true));
                    append_camera_group_items(child_id, false);
                }
                items.push_back(makeAction(
                    tr("scene.add_group_ellipsis"),
                    prefixedAction(std::format("add_group:{}", node_id)),
                    !items.empty()));
                if (showGroupMergeAction(*scene, node_id)) {
                    items.push_back(makeAction(
                        tr("scene.merge_to_single_ply"),
                        prefixedAction(std::format("merge_group:{}", node_id))));
                }
                items.push_back(makeAction(
                    tr("scene.ungroup"),
                    prefixedAction(std::format("ungroup:{}", node_id)), true));
            }

            if (node->type == core::NodeType::POINTCLOUD) {
                items.push_back(makeAction(
                    tr("scene.save_to_disk"),
                    prefixedAction(std::format("save_node:{}", node_id)),
                    !items.empty()));
            }

            if (isNodeComparableForSplitView(*scene, node_id)) {
                items.push_back(makeAction(
                    tr(string_keys::Scene::COMPARE_LEFT),
                    prefixedAction(std::format("compare_left:{}", node_id)),
                    !items.empty()));
                items.push_back(makeAction(
                    tr(string_keys::Scene::COMPARE_RIGHT),
                    prefixedAction(std::format("compare_right:{}", node_id))));
            }

            if (node_snapshots_.at(node_id).rename_enabled) {
                items.push_back(makeAction(
                    tr(string_keys::Scene::RENAME),
                    prefixedAction(std::format("rename:{}", node_id)),
                    !items.empty()));
            }

            if (node->type != core::NodeType::CAMERA &&
                node->type != core::NodeType::CAMERA_GROUP &&
                node->type != core::NodeType::CROPBOX &&
                node->type != core::NodeType::ELLIPSOID &&
                node->type != core::NodeType::CROP_POLYGON &&
                !node_snapshots_.at(node_id).locked) {
                items.push_back(makeAction(
                    tr("scene.duplicate"),
                    prefixedAction(std::format("duplicate:{}", node_id))));
            }

            if (node_snapshots_.at(node_id).draggable) {
                std::vector<std::pair<core::NodeId, std::string>> groups;
                for (const auto& [candidate_id, snapshot] : node_snapshots_) {
                    if (candidate_id != node_id && snapshot.type == core::NodeType::GROUP)
                        groups.emplace_back(candidate_id, snapshot.name);
                }
                if (!groups.empty()) {
                    items.push_back(makeLabel(tr("scene.move_to"), true));
                    items.push_back(makeAction(
                        tr("scene.move_to_root"),
                        prefixedAction(std::format("reparent:{}:{}", node_id, core::NULL_NODE)),
                        false, true));
                    std::ranges::sort(groups, [](const auto& a, const auto& b) {
                        return a.second < b.second;
                    });
                    for (const auto& [group_id, group_name] : groups) {
                        items.push_back(makeAction(
                            group_name,
                            prefixedAction(std::format("reparent:{}:{}", node_id, group_id)),
                            false, true));
                    }
                }
            }

            if (node_snapshots_.at(node_id).delete_enabled) {
                items.push_back(makeAction(
                    tr(string_keys::Scene::DELETE_ITEM),
                    prefixedAction(std::format("delete:{}", node_id)),
                    true));
            }
        }

        if (items.empty())
            return;

        context_menu_node_id_ = node_id;
        gui->globalContextMenu().request(std::move(items),
                                         panel_screen_x_ + mouse_x,
                                         panel_screen_y_ + mouse_y);
    }

    void SceneGraphElement::groupSelectedNodes() {
        if (selected_ids_.size() < 2)
            return;

        std::vector<core::NodeId> ids;
        ids.reserve(selected_ids_.size());
        core::NodeId parent_id = core::NULL_NODE;
        for (const core::NodeId id : selected_ids_) {
            const auto it = node_snapshots_.find(id);
            if (it == node_snapshots_.end() || !it->second.draggable || it->second.locked)
                return;
            if (ids.empty())
                parent_id = it->second.parent_id;
            else if (it->second.parent_id != parent_id)
                return;
            ids.push_back(id);
        }
        std::ranges::sort(ids, [this](const core::NodeId a, const core::NodeId b) {
            return siblingIndexOf(a) < siblingIndexOf(b);
        });

        std::vector<int32_t> command_ids;
        command_ids.reserve(ids.size());
        for (const auto id : ids)
            command_ids.push_back(static_cast<int32_t>(id));
        cmd::GroupNodesById{.node_ids = std::move(command_ids)}.emit();
    }

    void SceneGraphElement::ungroupSelectedNode() {
        if (selected_ids_.size() != 1)
            return;
        const core::NodeId id = *selected_ids_.begin();
        const auto it = node_snapshots_.find(id);
        if (it != node_snapshots_.end() && it->second.type == core::NodeType::GROUP)
            cmd::UngroupNodeById{.node_id = static_cast<int32_t>(id)}.emit();
    }

    void SceneGraphElement::showModelsHeaderContextMenu(const float mouse_x, const float mouse_y) {
        auto* gui = services().guiOrNull();
        if (!gui)
            return;

        std::vector<ContextMenuItem> items;
        items.push_back(makeAction(tr(string_keys::Scene::ADD_PLY), prefixedAction("add_ply_root")));
        items.push_back(makeAction(tr(string_keys::Scene::ADD_GROUP_ELLIPSIS), prefixedAction("add_group_root")));

        gui->globalContextMenu().request(std::move(items),
                                         panel_screen_x_ + mouse_x,
                                         panel_screen_y_ + mouse_y);
    }

    void SceneGraphElement::executeAction(const std::string& action) {
        auto* scene_manager = services().sceneOrNull();
        auto* scene = scene_manager ? &scene_manager->getScene() : nullptr;
        if (!scene_manager || !scene)
            return;

        const auto parts = splitAction(action);
        if (parts.empty())
            return;

        const std::string& kind = parts[0];
        if (kind == "align_models") {
            auto* gui = services().guiOrNull();
            auto* renderer = services().renderingOrNull();
            if (!gui || !gui->getViewer() || !renderer || op::modelAlignmentSession() ||
                selected_ids_.size() != 2 || !selected_ids_.contains(context_menu_node_id_))
                return;
            const auto other = std::ranges::find_if(selected_ids_, [&](const auto id) {
                return id != context_menu_node_id_;
            });
            const auto* reference = scene->getNodeById(context_menu_node_id_);
            const auto* mobile = scene->getNodeById(*other);
            if (!reference || !mobile || !op::ModelAlignmentOperator::canBegin(*scene, *reference, *mobile))
                return;
            op::OperatorProperties props;
            props.set("reference", reference->name);
            props.set("moving", mobile->name);
            op::operators().cancelModalOperator();
            op::operators().invoke(op::BuiltinOp::ModelAlignment, &props);
            return;
        }
        if (kind == "select_hierarchy") {
            if (selectionContainsOnlyCamerasInGroup(context_menu_node_id_))
                selectHierarchy(context_menu_node_id_);
            else
                selectHierarchyFromSelection();
            return;
        }
        if (kind == "group_selected") {
            groupSelectedNodes();
            return;
        }
        if (kind == "ungroup_selected") {
            ungroupSelectedNode();
            return;
        }
        if (kind == "ungroup" && parts.size() >= 2) {
            core::NodeId node_id = core::NULL_NODE;
            if (parseNodeId(parts[1], node_id))
                cmd::UngroupNodeById{.node_id = static_cast<int32_t>(node_id)}.emit();
            return;
        }
        if (kind == "go_to_camera" && parts.size() >= 2) {
            const int view_index = parts.size() >= 3 ? std::stoi(parts[2]) : cmd::kDefaultCameraViewIndex;
            cmd::GoToCamView{.cam_id = std::stoi(parts[1]), .view_index = view_index}.emit();
            if (auto* const viewer = lfs::python::get_visualizer()) {
                viewer->projectMarkSessionChapterCommitted("VIEW");
            }
            Blur();
        } else if (kind == "go_to_image" && parts.size() >= 2) {
            const int view_index = parts.size() >= 3 ? std::stoi(parts[2]) : cmd::kDefaultCameraViewIndex;
            cmd::OpenCameraPreview{.cam_id = std::stoi(parts[1]), .view_index = view_index}.emit();
        } else if (kind == "open_in_gt_compare" && parts.size() >= 2) {
            const int cam_uid = std::stoi(parts[1]);
            const int view_index = parts.size() >= 3 ? std::stoi(parts[2]) : cmd::kDefaultCameraViewIndex;
            auto* const rm = services().renderingOrNull();
            if (!rm || !rm->isGTComparisonActive())
                cmd::ToggleGTComparison{}.emit();
            cmd::GoToCamView{.cam_id = cam_uid, .view_index = view_index}.emit();
            if (auto* const viewer = lfs::python::get_visualizer()) {
                viewer->projectMarkSessionChapterCommitted("VIEW");
            }
            Blur();
        } else if ((kind == "compare_left" || kind == "compare_right") && parts.size() >= 2) {
            core::NodeId node_id = core::NULL_NODE;
            if (auto* const rm = services().renderingOrNull(); rm && parseNodeId(parts[1], node_id)) {
                const auto panel = kind == "compare_left"
                                       ? SplitViewPanelId::Left
                                       : SplitViewPanelId::Right;
                if (rm->setSplitViewNode(panel, node_id, true)) {
                    if (auto* const viewer = lfs::python::get_visualizer()) {
                        viewer->projectMarkSessionChapterCommitted("VIEW");
                    }
                }
            }
        } else if (kind == "show_in_file_manager" && parts.size() >= 2) {
            core::NodeId node_id = core::NULL_NODE;
            if (parseNodeId(parts[1], node_id)) {
                if (const auto* node = scene->getNodeById(node_id);
                    node && !node->image_path.empty()) {
                    if (!lfs::core::reveal_in_file_manager(
                            lfs::core::utf8_to_path(node->image_path))) {
                        LOG_WARN("Failed to reveal image in file manager: {}", node->image_path);
                    }
                }
            }
        } else if ((kind == "enable_train" || kind == "disable_train") && parts.size() >= 2) {
            core::NodeId node_id = core::NULL_NODE;
            if (parseNodeId(parts[1], node_id)) {
                const auto result = scene_manager->setCameraTrainingEnabledWithHistory(
                    node_id, kind == "enable_train");
                if (!result) {
                    if (auto* const gui = services().guiOrNull()) {
                        gui->enqueueToast({
                            .title = tr("scene.camera_selection"),
                            .message = std::string(result.error().user_message()),
                        });
                    }
                }
            }
        } else if (kind == "go_to_kf" && parts.size() >= 2) {
            cmd::SequencerGoToKeyframe{.keyframe_index = static_cast<size_t>(std::stoul(parts[1]))}.emit();
        } else if (kind == "update_kf" && parts.size() >= 2) {
            const size_t index = static_cast<size_t>(std::stoul(parts[1]));
            cmd::SequencerSelectKeyframe{.keyframe_index = index}.emit();
            cmd::SequencerUpdateKeyframe{}.emit();
        } else if (kind == "select_kf" && parts.size() >= 2) {
            cmd::SequencerSelectKeyframe{.keyframe_index = static_cast<size_t>(std::stoul(parts[1]))}.emit();
        } else if (kind == "add_kf") {
            cmd::SequencerAddKeyframe{}.emit();
        } else if ((kind == "enable_group_train" || kind == "disable_group_train" || kind == "invert_group_train") && parts.size() >= 2) {
            core::NodeId group_id = core::NULL_NODE;
            if (auto* gui = services().guiOrNull(); gui && parseNodeId(parts[1], group_id)) {
                const auto operation = kind == "enable_group_train"    ? AsyncTaskManager::CameraSelectionOperation::EnableAll
                                       : kind == "disable_group_train" ? AsyncTaskManager::CameraSelectionOperation::DisableAll
                                                                       : AsyncTaskManager::CameraSelectionOperation::Invert;
                if (const auto result = gui->asyncTasks().startCameraSelection({.operation = operation, .camera_group_id = group_id}); !result)
                    gui->enqueueToast({.title = tr("scene.camera_selection"), .message = std::string(result.error().user_message())});
            }
        } else if (kind == "remove_disabled_cameras" && parts.size() >= 2) {
            core::NodeId group_id = core::NULL_NODE;
            auto* removal_manager = services().sceneOrNull();
            if (!removal_manager || !parseNodeId(parts[1], group_id))
                return;
            if (const auto result = removal_manager->removeDisabledCamerasWithResult(group_id); !result)
                LOG_WARN("Failed to remove disabled cameras: {}", lfs::format_for_developer(result.error()));
        } else if (kind == "camera_selection" && parts.size() >= 3) {
            core::NodeId group_id = core::NULL_NODE;
            if (!parseNodeId(parts[2], group_id))
                return;
            lfs::python::set_camera_selection_operation(parts[1]);
            lfs::python::set_camera_selection_group_id(group_id);
            auto& panels = PanelRegistry::instance();
            if (const auto panel = panels.get_panel_instance("lfs.camera_selection"))
                panel->on_content_changed();
            panels.set_panel_enabled("lfs.camera_selection", true);
            panels.bring_panel_to_front("lfs.camera_selection");
        } else if (kind == "delete" && parts.size() >= 2) {
            core::NodeId node_id = core::NULL_NODE;
            if (parseNodeId(parts[1], node_id))
                requestDeleteNodes({node_id});
        } else if (kind == "rename" && parts.size() >= 2) {
            core::NodeId node_id = core::NULL_NODE;
            if (parseNodeId(parts[1], node_id)) {
                const auto snapshot_it = node_snapshots_.find(node_id);
                if (snapshot_it == node_snapshots_.end() || !snapshot_it->second.rename_enabled)
                    return;
                beginRename(node_id);
            }
        } else if (kind == "duplicate" && parts.size() >= 2) {
            core::NodeId node_id = core::NULL_NODE;
            if (parseNodeId(parts[1], node_id))
                cmd::DuplicateNodeById{.node_id = static_cast<int32_t>(node_id)}.emit();
        } else if (kind == "add_group" && parts.size() >= 2) {
            core::NodeId parent_id = core::NULL_NODE;
            if (parseNodeId(parts[1], parent_id))
                cmd::AddGroupByParentId{
                    .name = tr("scene.new_group_name"),
                    .parent_id = static_cast<int32_t>(parent_id)}
                    .emit();
        } else if (kind == "merge_group" && parts.size() >= 2) {
            core::NodeId node_id = core::NULL_NODE;
            if (parseNodeId(parts[1], node_id))
                cmd::MergeGroupById{.node_id = static_cast<int32_t>(node_id)}.emit();
        } else if (kind == "add_ply_root") {
            const auto path = OpenPointCloudFileDialog();
            if (!path.empty()) {
                cmd::LoadFile{.path = path, .is_dataset = false}.emit();
            }
        } else if (kind == "add_group_root") {
            cmd::AddGroupByParentId{
                .name = tr("scene.new_group_name"),
                .parent_id = static_cast<int32_t>(core::NULL_NODE)}
                .emit();
        } else if (kind == "export_colmap") {
            auto* gui = services().guiOrNull();
            if (!gui)
                return;

            const auto source = scene_manager->getColmapExportSource();
            if (!source || scene_manager->getScene().getAllCamerasCached()->empty()) {
                const std::string error = source ? LOC(lichtfeld::Strings::Runtime::COLMAP_REQUIRES_CAMERAS)
                                                 : LOC(lichtfeld::Strings::Runtime::COLMAP_REQUIRES_SOURCE_PATH);
                LOG_ERROR("COLMAP export failed: {}", error);
                state::ExportFailed{.error = error}.emit();
                return;
            }

            const auto selected_path = PickColmapSparseFolderDialog(source->from_scene ? std::filesystem::path{} : source->folder);
            if (selected_path.empty()) {
                return;
            }

            // The folder picker result is the export destination. Do not rewrite a selected
            // sparse root to sparse/0; overwrite checks and writes must hit the same folder.
            const auto output_path = selected_path;
            const std::string output_path_text = lfs::core::path_to_utf8(output_path);

            if (!colmapSparseDataExists(output_path)) {
                gui->asyncTasks().performExport(core::ExportFormat::COLMAP, output_path, {}, 0);
                return;
            }

            LOG_INFO("Confirming COLMAP sparse overwrite folder: {}", output_path_text);

            const std::string export_button = LOC("export.overwrite");
            const std::string written_files =
                LOCF("export_dialog.colmap_writes_sparse", source->binary ? "bin" : "txt");
            lfs::core::ModalRequest request;
            request.title = LOC(lichtfeld::Strings::Window::EXPORT);
            request.style = lfs::core::ModalStyle::Warning;
            request.width_dp = 560;
            request.body_rml =
                std::format("<div>{}</div>", LOC(lichtfeld::Strings::Runtime::COLMAP_OVERWRITE_MESSAGE)) +
                "<div class=\"content-row\" style=\"margin-top: 8dp;\">" +
                std::format("<span class=\"dim-text\">{} </span>", LOC(lichtfeld::Strings::Runtime::FOLDER_LABEL)) +
                encode(output_path_text) +
                "</div>"
                "<div class=\"warning-text\" style=\"margin-top: 8dp;\">" +
                encode(written_files) +
                "</div>";
            request.buttons = {
                {LOC(lichtfeld::Strings::Common::CANCEL), "secondary"},
                {export_button, "warning"},
            };
            request.on_result = [gui, output_path, export_button](const lfs::core::ModalResult& result) {
                if (result.button_label == export_button) {
                    gui->asyncTasks().performExport(core::ExportFormat::COLMAP, output_path, {}, 0);
                }
            };
            gui->enqueueModal(std::move(request));
        } else if (kind == "export_collision" && parts.size() >= 2) {
            core::NodeId id = core::NULL_NODE;
            if (!parseNodeId(parts[1], id))
                return;
            const auto* node = scene->getNodeById(id);
            if (!node || !node->collision)
                return;
            scene_manager->selectNode(node->name);
            op::operators().invoke("lfs_plugins.file_menu.CollisionOperator");
        } else if ((kind == "export_splat" || kind == "simplify") && parts.size() >= 2) {
            core::NodeId id = core::NULL_NODE;
            if (!parseNodeId(parts[1], id))
                return;
            const auto* node = scene->getNodeById(id);
            if (!node || node->type != core::NodeType::SPLAT)
                return;
            if (kind == "simplify") {
                scene_manager->selectNode(id);
                PanelRegistry::instance().set_panel_enabled("lfs.splat_simplify", true);
                return;
            }
            if (!selected_ids_.contains(id)) {
                scene_manager->clearSelection();
                scene_manager->selectNode(node->name);
            }
            std::vector<std::string> names{node->name};
            if (selected_ids_.contains(id) && selected_ids_.size() > 1) {
                names.clear();
                for (const auto selected : selected_ids_) {
                    const auto* candidate = scene->getNodeById(selected);
                    if (candidate && candidate->type == core::NodeType::SPLAT && candidate->model)
                        names.push_back(candidate->name);
                }
            }
            requestSplatExport(std::move(names));
            PanelRegistry::instance().set_panel_enabled("lfs.export", true);
        } else if (kind == "save_node" && parts.size() >= 2) {
            core::NodeId node_id = core::NULL_NODE;
            if (!parseNodeId(parts[1], node_id))
                return;
            if (scene->getNodeById(node_id))
                saveNodeToDisk(*scene, node_id);
        } else if (kind == "enable_all_selected_train") {
            toggleSelectedTraining(true);
        } else if (kind == "disable_all_selected_train") {
            toggleSelectedTraining(false);
        } else if (kind == "delete_selected") {
            requestDeleteSelection();
        } else if (kind == "set_easing" && parts.size() >= 3) {
            cmd::SequencerSetKeyframeEasing{
                .keyframe_index = static_cast<size_t>(std::stoul(parts[1])),
                .easing_type = std::stoi(parts[2]),
            }
                .emit();
        } else if (kind == "reparent" && parts.size() >= 3) {
            core::NodeId node_id = core::NULL_NODE;
            core::NodeId parent_id = core::NULL_NODE;
            if (!parseNodeId(parts[1], node_id) || !parseNodeId(parts[2], parent_id))
                return;
            cmd::ReparentNodeById{
                .node_id = static_cast<int32_t>(node_id),
                .new_parent_id = static_cast<int32_t>(parent_id)}
                .emit();
        }
    }

    bool SceneGraphElement::executeContextMenuAction(const std::string_view action) {
        if (!ownsContextMenuAction(action))
            return false;
        executeAction(std::string(action.substr(kContextActionPrefix.size())));
        return true;
    }

    void SceneGraphElement::ProcessDefaultAction(Rml::Event& event) {
        Element::ProcessDefaultAction(event);

        ensureDom();

        const std::string type = event.GetType();
        Rml::Element* target = event.GetTargetElement();
        if (!target)
            return;

        if (type == "click") {
            focusTree();

            if (isModelsHeaderTarget(target)) {
                toggleModelsSection();
                event.StopPropagation();
                return;
            }

            const std::string action = target->GetAttribute<Rml::String>("data-action", "");
            if (!action.empty()) {
                const core::NodeId node_id = nodeIdFromTarget(target);
                if (node_id != core::NULL_NODE) {
                    handleInlineAction(action, node_id);
                    event.StopPropagation();
                }
                return;
            }

            if (target->IsClassSet("expand-toggle")) {
                const core::NodeId node_id = nodeIdFromTarget(target);
                if (node_id != core::NULL_NODE) {
                    toggleExpand(node_id);
                    event.StopPropagation();
                }
                return;
            }

            if (isTextInputTarget(target))
                return;

            const core::NodeId node_id = nodeIdFromTarget(target);
            if (node_id != core::NULL_NODE) {
                handlePrimaryClick(node_id);
                event.StopPropagation();
            } else if (target == this || target == content_el_) {
                clearSelectedNodes();
                event.StopPropagation();
            }
        } else if (type == "dblclick") {
            if (isTextInputTarget(target))
                return;
            for (auto* current = target; current && current != this; current = current->GetParentNode()) {
                if (!current->GetAttribute<Rml::String>("data-action", "").empty()) {
                    event.StopPropagation();
                    return;
                }
            }
            const core::NodeId node_id = nodeIdFromTarget(target);
            if (node_id != core::NULL_NODE && activateNode(node_id))
                event.StopPropagation();
        } else if (type == "mousedown") {
            const int button = event.GetParameter("button", 0);
            if (button == 1) {
                const core::NodeId node_id = nodeIdFromTarget(target);
                if (node_id != core::NULL_NODE) {
                    handleSecondaryClick(node_id,
                                         event.GetParameter("mouse_x", 0.0f),
                                         event.GetParameter("mouse_y", 0.0f));
                    event.StopPropagation();
                } else if (target == this || target == content_el_ || isModelsHeaderTarget(target)) {
                    showModelsHeaderContextMenu(event.GetParameter("mouse_x", 0.0f),
                                                event.GetParameter("mouse_y", 0.0f));
                    event.StopPropagation();
                }
            }
        } else if (type == "keydown") {
            const auto key =
                static_cast<Rml::Input::KeyIdentifier>(event.GetParameter("key_identifier", 0));
            const bool event_ctrl = event.GetParameter<int>("ctrl_key", 0) != 0 || ctrlDown();
            const bool event_shift = event.GetParameter<int>("shift_key", 0) != 0 || shiftDown();

            if (key == Rml::Input::KI_ESCAPE && drag_source_id_ != core::NULL_NODE) {
                cancelDrag();
                event.StopPropagation();
                return;
            }

            if (isTextInputTarget(target))
                return;

            switch (key) {
            case Rml::Input::KI_UP:
                if (moveSelectionCursor(-1, event_shift, event_ctrl && !event_shift))
                    event.StopPropagation();
                break;
            case Rml::Input::KI_DOWN:
                if (moveSelectionCursor(1, event_shift, event_ctrl && !event_shift))
                    event.StopPropagation();
                break;
            case Rml::Input::KI_LEFT:
            case Rml::Input::KI_RIGHT: {
                const core::NodeId node_id = selectionCursor();
                const auto node_it = node_snapshots_.find(node_id);
                if (node_it != node_snapshots_.end() && node_it->second.has_children) {
                    const bool collapsed = collapsed_ids_.contains(node_id);
                    const bool should_toggle = key == Rml::Input::KI_LEFT ? !collapsed : collapsed;
                    if (should_toggle)
                        toggleExpand(node_id);
                    event.StopPropagation();
                }
                break;
            }
            case Rml::Input::KI_HOME:
                if (selectKeyboardRow(0, event_shift, false))
                    event.StopPropagation();
                break;
            case Rml::Input::KI_END:
                if (!flat_rows_.empty() &&
                    selectKeyboardRow(flat_rows_.size() - 1, event_shift, false))
                    event.StopPropagation();
                break;
            case Rml::Input::KI_RETURN: {
                const core::NodeId node_id = selectionCursor();
                if (node_id != core::NULL_NODE && activateNode(node_id))
                    event.StopPropagation();
                break;
            }
            case Rml::Input::KI_F2:
                if (selected_ids_.size() == 1)
                    beginRename(*selected_ids_.begin());
                event.StopPropagation();
                break;
            case Rml::Input::KI_DELETE:
                if (rename_node_id_ == core::NULL_NODE) {
                    requestDeleteSelection();
                    event.StopPropagation();
                }
                break;
            case Rml::Input::KI_ESCAPE:
                if (rename_node_id_ != core::NULL_NODE) {
                    cancelRename();
                    event.StopPropagation();
                } else if (!selected_ids_.empty()) {
                    clearSelectedNodes();
                    event.StopPropagation();
                }
                break;
            default:
                break;
            }
        } else if (type == "scroll") {
            syncVisibleRows(false);
        } else if (type == "blur") {
            if (rename_node_id_ != core::NULL_NODE && target->GetTagName() == "input")
                confirmRename();
        }
    }

    void SceneGraphElement::DragListener::ProcessEvent(Rml::Event& event) {
        if (owner)
            owner->handleDragEvent(event);
    }

    void SceneGraphElement::handleDragEvent(Rml::Event& event) {
        ensureDom();

        const std::string type = event.GetType();
        Rml::Element* const target = event.GetTargetElement();
        if (!target)
            return;

        if (type == "dragstart") {
            drag_cancelled_ = false;
            drag_hovered_id_ = core::NULL_NODE;
            drag_source_id_ = nodeIdFromTarget(target);
            const auto source_it = node_snapshots_.find(drag_source_id_);
            if (source_it == node_snapshots_.end() || !source_it->second.draggable) {
                cancelDrag();
                return;
            }
            drag_node_ids_ = draggedNodeIds();
            if (drag_payload_token_ != 0) {
                if (auto* const gui = services().guiOrNull()) {
                    gui->rmluiManager().cancelDragPayload(drag_payload_token_);
                }
                drag_payload_token_ = 0;
            }
            if (drag_node_ids_.size() == 1) {
                if (const auto* const scene_manager = services().sceneOrNull();
                    scene_manager && isNodeComparableForSplitView(scene_manager->getScene(), drag_source_id_)) {
                    if (auto* const gui = services().guiOrNull()) {
                        drag_payload_token_ = gui->rmluiManager().beginDragPayload(
                            "application/x-lichtfeld-scene-node",
                            std::to_string(drag_source_id_),
                            source_it->second.name);
                    }
                }
            }
            if (source_it->second.type == core::NodeType::SPLAT || source_it->second.type == core::NodeType::GROUP) {
                // External copies include the full selected hierarchy, even when
                // rows are collapsed or locked. Keep internal reparenting rules.
                std::vector<core::NodeId> roots{drag_source_id_};
                if (selected_ids_.contains(drag_source_id_)) {
                    roots.assign(selected_ids_.begin(), selected_ids_.end());
                    std::ranges::sort(roots);
                }
                beginExternalTransfer(drag_source_id_, true, std::move(roots));
            }
            auto_expanded_group_id_ = core::NULL_NODE;
            auto_expand_hovered_group_id_ = core::NULL_NODE;
            dropped_into_auto_expanded_group_id_ = core::NULL_NODE;
            auto_expand_deadline_ = {};
            last_drag_scroll_time_ = {};
            LOG_DEBUG("[scene-graph] dragstart source={}", drag_source_id_);
            clearDropState();
            showDragGhost(drag_source_id_,
                          event.GetParameter("mouse_x", 0.0f),
                          event.GetParameter("mouse_y", 0.0f));
            markStateDirty();
        } else if (type == "dragend") {
            if (drag_payload_token_ != 0) {
                if (auto* const gui = services().guiOrNull()) {
                    gui->rmluiManager().endDragPayload(drag_payload_token_);
                }
                drag_payload_token_ = 0;
            }
            external_armed_ = false;
            if (!external_native_active_) {
                external_provider_ = {};
                external_progress_.reset();
            }
            if (auto_expanded_group_id_ != core::NULL_NODE &&
                dropped_into_auto_expanded_group_id_ != auto_expanded_group_id_) {
                collapsed_ids_.insert(auto_expanded_group_id_);
                tree_rebuild_needed_ = true;
                markStateDirty();
            }
            drag_source_id_ = core::NULL_NODE;
            drag_node_ids_.clear();
            clearDropState();
            hideDragGhost();
            auto_expanded_group_id_ = core::NULL_NODE;
            auto_expand_hovered_group_id_ = core::NULL_NODE;
            dropped_into_auto_expanded_group_id_ = core::NULL_NODE;
            auto_expand_deadline_ = {};
            last_drag_scroll_time_ = {};
            drag_hovered_id_ = core::NULL_NODE;
            markStateDirty();
        } else if (type == "dragover") {
            if (drag_source_id_ != core::NULL_NODE && !drag_cancelled_) {
                updateDragAutoScroll(event.GetParameter("mouse_y", 0.0f));
                moveDragGhost(event.GetParameter("mouse_x", 0.0f),
                              event.GetParameter("mouse_y", 0.0f));
                RowSlot* const slot = rowSlotFromTarget(target);
                const core::NodeId hovered = slot ? slot->bound_id : core::NULL_NODE;
                bool content_target = target == content_el_;
                for (auto* current = target; !content_target && current && current != this;
                     current = current->GetParentNode()) {
                    content_target = current->GetParentNode() == content_el_;
                }
                const bool allow_empty_root_end = target == this || content_target;
                updateDropTarget(slot, hovered, event.GetParameter("mouse_y", 0.0f),
                                 allow_empty_root_end);
            }
        } else if (type == "dragout") {
            if (drag_source_id_ != core::NULL_NODE && !drag_cancelled_) {
                drag_hovered_id_ = core::NULL_NODE;
                updateDragAutoExpand(drag_hovered_id_);
                clearDropState();
            }
        } else if (type == "dragdrop") {
            if (drag_payload_token_ != 0) {
                if (auto* const gui = services().guiOrNull()) {
                    gui->rmluiManager().cancelDragPayload(drag_payload_token_);
                }
                drag_payload_token_ = 0;
            }
            if (drag_cancelled_) {
                hideDragGhost();
                return;
            }
            if (services().sceneOrNull() && drag_source_id_ != core::NULL_NODE) {
                RowSlot* const slot = rowSlotFromTarget(target);
                const core::NodeId hovered = slot ? slot->bound_id : core::NULL_NODE;
                bool content_target = target == content_el_;
                for (auto* current = target; !content_target && current && current != this;
                     current = current->GetParentNode()) {
                    content_target = current->GetParentNode() == content_el_;
                }
                const bool allow_empty_root_end = target == this || content_target;
                updateDropTarget(slot, hovered, event.GetParameter("mouse_y", 0.0f),
                                 allow_empty_root_end);
                LOG_DEBUG("[scene-graph] dragdrop source={} hovered={} valid={} parent={} index={}",
                          drag_source_id_, hovered, drop_valid_, drop_parent_id_, drop_index_);
                commitDrop();
            } else {
                drag_source_id_ = core::NULL_NODE;
                clearDropState();
            }
            hideDragGhost();
        } else if (type == "keydown") {
            const auto key =
                static_cast<Rml::Input::KeyIdentifier>(event.GetParameter("key_identifier", 0));
            if (key == Rml::Input::KI_ESCAPE && drag_source_id_ != core::NULL_NODE) {
                cancelDrag();
                event.StopPropagation();
            }
        }
    }

} // namespace lfs::vis::gui
