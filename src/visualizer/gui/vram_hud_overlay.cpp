/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/vram_hud_overlay.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/number_format.hpp"
#include "core/services.hpp"
#include "core/user_paths.hpp"
#include "diagnostics/vram_ledger_model.hpp"
#include "gui/gpu_memory_query.hpp"
#include "gui/layout_state.hpp"
#include "gui/rmlui/elements/vram_timeline_element.hpp"
#include "gui/string_keys.hpp"
#include "gui/vram_hud_geometry.hpp"
#include "training/trainer.hpp"
#include "training/training_manager.hpp"
#include "visualizer/app_store.hpp"

#include <RmlUi/Core/Context.h>
#include <RmlUi/Core/Element.h>
#include <RmlUi/Core/ElementDocument.h>
#include <RmlUi/Core/Elements/ElementFormControlInput.h>
#include <RmlUi/Core/Event.h>
#include <RmlUi/Core/ID.h>
#include <RmlUi/Core/Types.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <numeric>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lfs::vis::gui {

    namespace {

        constexpr int kRowIndentPx = 10;
        constexpr std::size_t kDefaultCollapseDepth = 2;
        constexpr std::size_t kMaxAnnotationRows = 512;
        constexpr float kMinHudWidthPx = 360.0f;
        constexpr float kMinHudHeightPx = 200.0f;
        constexpr std::array<std::string_view, lfs::diagnostics::kVramOwnerCount> kOwnerKeys{
            "ui.vram_model", "ui.vram_optimizer", "ui.vram_rasterizer", "ui.vram_loss_step",
            "ui.vram_densification", "ui.vram_image_io", "ui.vram_viewer",
            "ui.vram_allocator_slack", "ui.vram_context", "ui.vram_unattributed"};

        struct SummaryRowSpec {
            std::string_view key;
            std::string_view label;
        };

        constexpr SummaryRowSpec kSummaryRows[] = {
            {"process", "Process"},
            {"cuda_context", "GPU used (all procs)"},
            {"cuda_pool_used", "CUDA pool used"},
            {"cuda_pool_reserved", "CUDA pool reserved"},
            {"cuda_pool_fragmentation", "Pool fragmentation"},
            {"pinned_host", "Pinned host"},
            {"vulkan_blocks", "Vulkan VMA blocks"},
            {"allocator_peak", "Allocator peak"},
            {"events", "Events"},
            {"iter_events", "Events (iter)"},
        };

        void escapeRmlInto(std::string& out, std::string_view text) {
            out.reserve(out.size() + text.size());
            for (const char c : text) {
                switch (c) {
                case '&': out += "&amp;"; break;
                case '<': out += "&lt;"; break;
                case '>': out += "&gt;"; break;
                case '"': out += "&quot;"; break;
                case '\'': out += "&#39;"; break;
                default: out.push_back(c); break;
                }
            }
        }

        [[nodiscard]] std::string formatBytes(std::size_t bytes) {
            constexpr double kKiB = 1024.0;
            constexpr double kMiB = 1024.0 * kKiB;
            constexpr double kGiB = 1024.0 * kMiB;
            const double v = static_cast<double>(bytes);
            if (v >= kGiB)
                return std::format("{:.2f} GiB", v / kGiB);
            if (v >= kMiB)
                return std::format("{:.1f} MiB", v / kMiB);
            if (v >= kKiB)
                return std::format("{:.1f} KiB", v / kKiB);
            return std::format("{} B", bytes);
        }

        [[nodiscard]] std::string formatSignedBytes(std::int64_t bytes) {
            if (bytes == 0)
                return "0 B";
            const auto magnitude = static_cast<std::size_t>(std::llabs(bytes));
            return std::format("{}{}", bytes > 0 ? "+" : "-", formatBytes(magnitude));
        }

        [[nodiscard]] std::string formatTime(double ms) {
            if (ms <= 0.0)
                return "--";
            if (ms < 0.01)
                return std::format("{:.1f} us", ms * 1000.0);
            if (ms < 1.0)
                return std::format("{:.2f} ms", ms);
            if (ms < 100.0)
                return std::format("{:.1f} ms", ms);
            return std::format("{:.0f} ms", ms);
        }

        [[nodiscard]] std::string formatPercent(std::size_t part, std::size_t total) {
            if (part == 0 || total == 0)
                return {};
            return std::format("{:.1f}%", 100.0 * static_cast<double>(part) / static_cast<double>(total));
        }

        [[nodiscard]] std::string displayedDeviceName(std::string_view snapshot_name,
                                                      std::string_view queried_name) {
            if (!snapshot_name.empty())
                return std::string(snapshot_name);
            return queried_name.empty() ? std::string("No device") : std::string(queried_name);
        }

        [[nodiscard]] std::string trackingOffSummaryKey(const GpuMemoryInfo& memory,
                                                        std::string_view snapshot_device) {
            const auto used = memory.process_valid ? memory.process_used : 0;
            const std::string extra = memory.process_over_budget
                                          ? LOC("ui.vram_over_budget")
                                          : (memory.process_valid ? formatPercent(used, memory.total) : "");
            return std::format("{}|{}|{}|{}|{}", memory.process_valid ? formatBytes(used) : "—", extra,
                               formatBytes(memory.total_used), formatPercent(memory.total_used, memory.total),
                               displayedDeviceName(snapshot_device, memory.device_name));
        }

        [[nodiscard]] std::size_t bestProcessTotal(const lfs::diagnostics::VramProfilerSnapshot& s) {
            if (s.process.process_memory_valid && s.process.total > 0)
                return s.process.total;
            if (s.process.cuda_memory_valid && s.process.cuda_total > 0)
                return s.process.cuda_total;
            return 0;
        }

        [[nodiscard]] std::size_t bestProcessUsed(const lfs::diagnostics::VramProfilerSnapshot& s) {
            if (s.process.process_memory_valid && s.process.process_used > 0)
                return s.process.process_used;
            return 0;
        }

        void setText(Rml::Element* el, std::string& cache, std::string&& value) {
            if (!el || cache == value)
                return;
            cache = std::move(value);
            std::string rml;
            escapeRmlInto(rml, cache);
            el->SetInnerRML(Rml::String(rml));
        }

        void setRawRml(Rml::Element* el, std::string& cache, std::string&& value) {
            if (!el || cache == value)
                return;
            cache = std::move(value);
            el->SetInnerRML(Rml::String(cache));
        }

        void applyRowClasses(Rml::Element* el, std::string& cache, std::string&& classes) {
            if (cache == classes)
                return;
            cache = std::move(classes);
            el->SetAttribute("class", Rml::String(cache));
        }

        [[nodiscard]] std::string buildSummaryRowValueRml(std::string_view value, std::string_view extra) {
            std::string rml;
            rml.reserve(value.size() + extra.size() + 2);
            escapeRmlInto(rml, value);
            if (!extra.empty()) {
                rml.push_back(' ');
                escapeRmlInto(rml, extra);
            }
            return rml;
        }

        Rml::Element* createSpan(Rml::ElementDocument* doc, Rml::Element* parent,
                                 std::string_view class_name) {
            auto element_ptr = doc->CreateElement("span");
            element_ptr->SetAttribute("class", Rml::String(class_name));
            return parent->AppendChild(std::move(element_ptr));
        }

        [[nodiscard]] std::string toLowerAscii(std::string_view in) {
            std::string out;
            out.reserve(in.size());
            for (const char c : in)
                out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
            return out;
        }

        [[nodiscard]] const char* closureClass(
            const lfs::diagnostics::LedgerClosureState state) noexcept {
            using lfs::diagnostics::LedgerClosureState;
            switch (state) {
            case LedgerClosureState::Closed: return "closed";
            case LedgerClosureState::Gap: return "gap";
            case LedgerClosureState::Over: return "over";
            }
            return "gap";
        }

        constexpr const char* kGoodIcon = R"(<img class="ui-glyph ledger-icon good" src="../icon/ui/good.png"/>)";
        constexpr const char* kFlagIcon = R"(<img class="ui-glyph ledger-icon flag" src="../icon/ui/flag.png"/>)";
        constexpr const char* kOverIcon = R"(<img class="ui-glyph ledger-icon over" src="../icon/ui/over.png"/>)";
        constexpr const char* kInheritIcon = R"(<img class="ui-glyph ledger-icon inherit" src="../icon/ui/inherit.png"/>)";

        [[nodiscard]] const char* closureGlyph(
            const lfs::diagnostics::LedgerClosureState state) noexcept {
            using lfs::diagnostics::LedgerClosureState;
            switch (state) {
            case LedgerClosureState::Closed: return kGoodIcon;
            case LedgerClosureState::Gap: return kFlagIcon;
            case LedgerClosureState::Over: return kOverIcon;
            }
            return kFlagIcon;
        }

        [[nodiscard]] Rml::Vector2f contextSize(Rml::ElementDocument* document) {
            if (!document)
                return {};
            auto* context = document->GetContext();
            if (!context)
                return {};
            const auto dimensions = context->GetDimensions();
            return {
                static_cast<float>(dimensions.x),
                static_cast<float>(dimensions.y),
            };
        }

        [[nodiscard]] Rml::Vector2f viewportOrigin(Rml::Element* root,
                                                   Rml::Vector2f supplied_origin,
                                                   bool has_supplied_geometry) {
            if (has_supplied_geometry)
                return supplied_origin;
            auto* const parent = root ? root->GetOffsetParent() : nullptr;
            return parent ? parent->GetAbsoluteOffset() : Rml::Vector2f{};
        }

        [[nodiscard]] Rml::Vector2f viewportSize(Rml::Element* root,
                                                 Rml::ElementDocument* document,
                                                 Rml::Vector2f supplied_size,
                                                 bool has_supplied_geometry) {
            if (has_supplied_geometry)
                return supplied_size;
            auto* const parent = root ? root->GetOffsetParent() : nullptr;
            return parent ? parent->GetBox().GetSize() : contextSize(document);
        }

    } // namespace

    VramHudOverlay::VramHudOverlay() {
        click_listener_.owner = this;
        header_drag_listener_.owner = this;
        resize_drag_listener_.owner = this;
        filter_listener_.owner = this;
        filter_clear_listener_.owner = this;
        tab_listener_.owner = this;
        anno_filter_listener_.owner = this;
        anno_filter_clear_listener_.owner = this;
        timeline_listener_.owner = this;
        loadPersistedState();
    }

    VramHudOverlay::~VramHudOverlay() = default;

    void VramHudOverlay::loadPersistedState() {
        LayoutState ls;
        ls.load();
        pos_x_ = ls.vram_hud_x;
        pos_y_ = ls.vram_hud_y;
        size_w_ = ls.vram_hud_width;
        size_h_ = ls.vram_hud_height;
        opacity_ = ls.vram_hud_opacity;
        snap_corner_ = ls.vram_hud_snap_corner;
        window_seconds_ = ls.vram_hud_window_seconds;
        iteration_axis_ = ls.vram_hud_iteration_axis;
        device_scale_ = ls.vram_hud_device_scale;
        visible_categories_ = static_cast<std::uint16_t>(ls.vram_hud_visible_categories);
        movers_collapsed_ = ls.vram_hud_movers_collapsed;
        peak_collapsed_ = ls.vram_hud_peak_collapsed;
        if (ls.vram_hud_active_tab == "overview" || ls.vram_hud_active_tab == "ledger" ||
            ls.vram_hud_active_tab == "allocations" ||
            ls.vram_hud_active_tab == "annotations" || ls.vram_hud_active_tab == "tree") {
            active_tab_ = ls.vram_hud_active_tab;
        }
        collapsed_paths_.clear();
        default_collapse_applied_ = false;
        ledger_default_collapse_applied_ = false;
        for (const auto& p : ls.vram_hud_collapsed_paths) {
            collapsed_paths_.insert(p);
            if (p.rfind("ledger/", 0) == 0) {
                ledger_default_collapse_applied_ = true;
            } else {
                default_collapse_applied_ = true;
            }
        }
    }

    void VramHudOverlay::schedulePersistSave() {
        persistence_dirty_ = true;
    }

    void VramHudOverlay::persistNow() {
        if (!persistence_dirty_)
            return;
        (void)sanitizeGeometry();
        LayoutState ls;
        ls.load();
        ls.vram_hud_x = pos_x_;
        ls.vram_hud_y = pos_y_;
        ls.vram_hud_width = size_w_;
        ls.vram_hud_height = size_h_;
        ls.vram_hud_active_tab = active_tab_;
        ls.vram_hud_collapsed_paths.assign(collapsed_paths_.begin(), collapsed_paths_.end());
        ls.vram_hud_opacity = opacity_;
        ls.vram_hud_snap_corner = snap_corner_;
        ls.vram_hud_window_seconds = window_seconds_;
        ls.vram_hud_iteration_axis = iteration_axis_;
        ls.vram_hud_device_scale = device_scale_;
        ls.vram_hud_visible_categories = visible_categories_;
        ls.vram_hud_movers_collapsed = movers_collapsed_;
        ls.vram_hud_peak_collapsed = peak_collapsed_;
        ls.saveUserPreferences();
        persistence_dirty_ = false;
    }

    void VramHudOverlay::onDocumentLoaded(Rml::ElementDocument* document) {
        document_ = document;
        geometry_initialized_ = false;
        listeners_attached_ = false;
        rows_by_path_.clear();
        counter_rows_by_key_.clear();
        allocs_rows_.clear();
        ledger_rows_.clear();
        anno_rows_.clear();
        cached_allocs_summary_.clear();
        cached_anno_summary_.clear();
        summary_by_key_.clear();
        cached_iteration_text_.clear();
        cached_throughput_text_.clear();
        cached_device_text_.clear();
        cached_ledger_process_.clear();
        cached_ledger_attributed_.clear();
        cached_ledger_residual_.clear();
        cached_ledger_epsilon_.clear();
        cached_ledger_closure_.clear();
        cached_ledger_over_banner_.clear();
        last_sequence_ = 0;
        last_timeline_rendered_ms_ = 0;
        has_language_generation_ = false;
        last_visible_ = false;
        last_perf_snapshot_.reset();
        last_perf_visible_ = false;
        last_perf_expanded_ = true;
        root_ = nullptr;
        perf_strip_ = nullptr;
        perf_strip_header_ = nullptr;
        perf_card_ = nullptr;
        perf_rate_ = nullptr;
        perf_vram_process_ = nullptr;
        perf_vram_other_ = nullptr;
        perf_vram_free_ = nullptr;
        perf_vram_value_ = nullptr;
        perf_vram_badge_ = nullptr;
        cached_vram_badge_.clear();
        perf_ram_process_ = nullptr;
        perf_ram_other_ = nullptr;
        perf_ram_free_ = nullptr;
        perf_ram_value_ = nullptr;
        perf_gpu_fill_ = nullptr;
        perf_gpu_value_ = nullptr;
        perf_cpu_fill_ = nullptr;
        perf_cpu_value_ = nullptr;
        perf_core_strip_ = nullptr;
        spark_vram_root_ = nullptr;
        spark_ram_root_ = nullptr;
        spark_gpu_root_ = nullptr;
        spark_cpu_root_ = nullptr;
        timeline_element_ = nullptr;
        mini_timeline_element_ = nullptr;
        timeline_legend_ = nullptr;
        timeline_axis_ = nullptr;
        timeline_x_axis_ = nullptr;
        timeline_markers_ = nullptr;
        timeline_capacity_ = nullptr;
        timeline_tooltip_ = nullptr;
        timeline_crosshair_ = nullptr;
        peak_root_ = nullptr;
        movers_root_ = nullptr;
        mover_filter_ = nullptr;
        health_ = nullptr;
        strip_health_ = nullptr;
        export_path_ = nullptr;
        header_ = nullptr;
        resize_handle_ = nullptr;
        filter_input_ = nullptr;
        iteration_label_ = nullptr;
        throughput_label_ = nullptr;
        summary_root_ = nullptr;
        counters_root_ = nullptr;
        counters_empty_ = nullptr;
        panel_overview_ = nullptr;
        panel_ledger_ = nullptr;
        panel_allocations_ = nullptr;
        panel_tree_ = nullptr;
        tabs_root_ = nullptr;
        allocs_rows_root_ = nullptr;
        allocs_summary_value_ = nullptr;
        tracking_off_ = nullptr;
        ledger_process_ = nullptr;
        ledger_attributed_ = nullptr;
        ledger_residual_ = nullptr;
        ledger_epsilon_ = nullptr;
        ledger_closure_ = nullptr;
        ledger_over_banner_ = nullptr;
        ledger_rows_root_ = nullptr;
        panel_annotations_ = nullptr;
        anno_rows_root_ = nullptr;
        anno_summary_value_ = nullptr;
        anno_filter_input_ = nullptr;
        anno_filter_clear_ = nullptr;
        rows_root_ = nullptr;
        device_label_ = nullptr;
        empty_row_ = nullptr;

        if (!document_)
            return;

        root_ = document_->GetElementById("vram-hud-overlay");
        perf_strip_ = document_->GetElementById("perf-hud-strip");
        perf_strip_header_ = document_->GetElementById("perf-hud-strip-header");
        perf_card_ = document_->GetElementById("perf-hud-card");
        perf_rate_ = document_->GetElementById("perf-hud-strip-rate");
        perf_vram_process_ = document_->GetElementById("perf-hud-vram-process");
        perf_vram_other_ = document_->GetElementById("perf-hud-vram-other");
        perf_vram_free_ = document_->GetElementById("perf-hud-vram-free");
        perf_vram_value_ = document_->GetElementById("perf-hud-vram-value");
        perf_vram_badge_ = document_->GetElementById("perf-hud-vram-badge");
        perf_ram_process_ = document_->GetElementById("perf-hud-ram-process");
        perf_ram_other_ = document_->GetElementById("perf-hud-ram-other");
        perf_ram_free_ = document_->GetElementById("perf-hud-ram-free");
        perf_ram_value_ = document_->GetElementById("perf-hud-ram-value");
        perf_gpu_fill_ = document_->GetElementById("perf-hud-gpu-fill");
        perf_gpu_value_ = document_->GetElementById("perf-hud-gpu-value");
        perf_cpu_fill_ = document_->GetElementById("perf-hud-cpu-fill");
        perf_cpu_value_ = document_->GetElementById("perf-hud-cpu-value");
        perf_core_strip_ = document_->GetElementById("perf-hud-core-strip");
        spark_vram_root_ = document_->GetElementById("perf-hud-spark-vram");
        spark_ram_root_ = document_->GetElementById("perf-hud-spark-ram");
        spark_gpu_root_ = document_->GetElementById("perf-hud-spark-gpu");
        spark_cpu_root_ = document_->GetElementById("perf-hud-spark-cpu");
        timeline_element_ = dynamic_cast<VramTimelineElement*>(document_->GetElementById("vram-hud-timeline"));
        mini_timeline_element_ = dynamic_cast<VramTimelineElement*>(document_->GetElementById("vram-hud-mini-timeline"));
        timeline_legend_ = document_->GetElementById("vram-hud-timeline-legend");
        timeline_axis_ = document_->GetElementById("vram-hud-timeline-axis");
        timeline_x_axis_ = document_->GetElementById("vram-hud-timeline-x-axis");
        timeline_markers_ = document_->GetElementById("vram-hud-timeline-markers");
        timeline_capacity_ = document_->GetElementById("vram-hud-timeline-capacity");
        timeline_tooltip_ = document_->GetElementById("vram-hud-timeline-tooltip");
        timeline_crosshair_ = document_->GetElementById("vram-hud-crosshair");
        peak_root_ = document_->GetElementById("vram-hud-peak");
        movers_root_ = document_->GetElementById("vram-hud-movers");
        mover_filter_ = document_->GetElementById("vram-hud-mover-filter");
        health_ = document_->GetElementById("vram-hud-health");
        strip_health_ = document_->GetElementById("vram-hud-strip-health");
        export_path_ = document_->GetElementById("vram-hud-export-path");
        header_ = document_->GetElementById("vram-hud-header");
        resize_handle_ = document_->GetElementById("vram-hud-resize");
        filter_input_ = document_->GetElementById("vram-hud-filter");
        filter_clear_ = document_->GetElementById("vram-hud-filter-clear");
        iteration_label_ = document_->GetElementById("vram-hud-iteration");
        throughput_label_ = document_->GetElementById("vram-hud-throughput");
        summary_root_ = document_->GetElementById("vram-hud-summary");
        counters_root_ = document_->GetElementById("vram-hud-counters");
        counters_empty_ = document_->GetElementById("vram-hud-counters-empty");
        panel_overview_ = document_->GetElementById("vram-hud-panel-overview");
        panel_ledger_ = document_->GetElementById("vram-hud-panel-ledger");
        panel_allocations_ = document_->GetElementById("vram-hud-panel-allocations");
        panel_tree_ = document_->GetElementById("vram-hud-panel-tree");
        tabs_root_ = document_->GetElementById("vram-hud-tabs");
        allocs_rows_root_ = document_->GetElementById("vram-hud-allocs-rows");
        allocs_summary_value_ = document_->GetElementById("vram-hud-allocs-summary-value");
        tracking_off_ = document_->GetElementById("perf-hud-tracking-off");
        ledger_process_ = document_->GetElementById("perf-hud-ledger-process");
        ledger_attributed_ = document_->GetElementById("perf-hud-ledger-attributed");
        ledger_residual_ = document_->GetElementById("perf-hud-ledger-residual");
        ledger_epsilon_ = document_->GetElementById("perf-hud-ledger-epsilon");
        ledger_closure_ = document_->GetElementById("perf-hud-ledger-closure");
        ledger_over_banner_ = document_->GetElementById("perf-hud-ledger-over-banner");
        ledger_rows_root_ = document_->GetElementById("perf-hud-ledger-rows");
        panel_annotations_ = document_->GetElementById("vram-hud-panel-annotations");
        anno_rows_root_ = document_->GetElementById("vram-hud-anno-rows");
        anno_summary_value_ = document_->GetElementById("vram-hud-anno-summary-value");
        anno_filter_input_ = document_->GetElementById("vram-hud-anno-filter");
        anno_filter_clear_ = document_->GetElementById("vram-hud-anno-filter-clear");
        rows_root_ = document_->GetElementById("vram-hud-rows");

        if (counters_root_) {
            for (auto* it = counters_root_->GetFirstChild(); it != nullptr;) {
                auto* next = it->GetNextSibling();
                if (it != counters_empty_)
                    counters_root_->RemoveChild(it);
                it = next;
            }
        }
        if (allocs_rows_root_)
            allocs_rows_root_->SetInnerRML("");
        if (ledger_rows_root_)
            ledger_rows_root_->SetInnerRML("");
        if (anno_rows_root_)
            anno_rows_root_->SetInnerRML("");

        if (summary_root_) {
            summary_root_->SetInnerRML("");
            for (const auto& spec : kSummaryRows) {
                auto row_ptr = document_->CreateElement("div");
                row_ptr->SetAttribute("class", "vram-hud-summary-row");
                auto* row = summary_root_->AppendChild(std::move(row_ptr));

                auto* label = createSpan(document_, row, "vram-hud-summary-label");
                label->SetInnerRML(Rml::String(spec.label));

                auto* value = createSpan(document_, row, "vram-hud-summary-value");
                summary_by_key_[std::string(spec.key)] = SummaryEntry{value, {}};
            }
            auto device_ptr = document_->CreateElement("div");
            device_ptr->SetAttribute("class", "vram-hud-device");
            device_label_ = summary_root_->AppendChild(std::move(device_ptr));
        }

        if (rows_root_) {
            rows_root_->SetInnerRML("");
            auto empty_ptr = document_->CreateElement("div");
            empty_ptr->SetAttribute("class", "vram-hud-empty");
            empty_ptr->SetInnerRML(
                lfs::event::LocalizationManager::getInstance().get("toolbar.waiting_training_diagnostics"));
            empty_row_ = rows_root_->AppendChild(std::move(empty_ptr));
        }

        if (filter_input_) {
            if (auto* input = dynamic_cast<Rml::ElementFormControlInput*>(filter_input_))
                input->SetValue(Rml::String(filter_text_));
        }
        updateFilterClearVisibility();

        refreshTabClasses();
        attachListeners();
        apply();
    }

    void VramHudOverlay::onDocumentDestroyed() {
        persistNow();
        document_ = nullptr;
        geometry_initialized_ = false;
        has_viewport_geometry_ = false;
        root_ = nullptr;
        header_ = nullptr;
        resize_handle_ = nullptr;
        filter_input_ = nullptr;
        iteration_label_ = nullptr;
        throughput_label_ = nullptr;
        summary_root_ = nullptr;
        counters_root_ = nullptr;
        counters_empty_ = nullptr;
        panel_overview_ = nullptr;
        panel_ledger_ = nullptr;
        panel_allocations_ = nullptr;
        panel_tree_ = nullptr;
        tabs_root_ = nullptr;
        allocs_rows_root_ = nullptr;
        allocs_summary_value_ = nullptr;
        tracking_off_ = nullptr;
        ledger_process_ = nullptr;
        ledger_attributed_ = nullptr;
        ledger_residual_ = nullptr;
        ledger_epsilon_ = nullptr;
        ledger_closure_ = nullptr;
        ledger_over_banner_ = nullptr;
        ledger_rows_root_ = nullptr;
        panel_annotations_ = nullptr;
        anno_rows_root_ = nullptr;
        anno_summary_value_ = nullptr;
        anno_filter_input_ = nullptr;
        anno_filter_clear_ = nullptr;
        rows_root_ = nullptr;
        device_label_ = nullptr;
        empty_row_ = nullptr;
        rows_by_path_.clear();
        counter_rows_by_key_.clear();
        allocs_rows_.clear();
        ledger_rows_.clear();
        summary_by_key_.clear();
        listeners_attached_ = false;
        dragging_header_ = false;
        dragging_resize_ = false;
        pointer_captured_ = false;
    }

    void VramHudOverlay::attachListeners() {
        if (listeners_attached_)
            return;
        if (root_) {
            root_->AddEventListener(Rml::EventId::Click, &click_listener_);
            // Expanded→compact return path: double-click the card header.
            root_->AddEventListener(Rml::EventId::Dblclick, &click_listener_);
            root_->AddEventListener(Rml::EventId::Mouseover, &click_listener_);
            root_->AddEventListener(Rml::EventId::Mouseout, &click_listener_);
        }
        if (header_) {
            header_->AddEventListener(Rml::EventId::Mousedown, &header_drag_listener_);
            header_->AddEventListener(Rml::EventId::Dragstart, &header_drag_listener_);
            header_->AddEventListener(Rml::EventId::Drag, &header_drag_listener_);
            header_->AddEventListener(Rml::EventId::Dragend, &header_drag_listener_);
            header_->AddEventListener(Rml::EventId::Dblclick, &click_listener_);
        }
        if (perf_strip_header_) {
            perf_strip_header_->AddEventListener(Rml::EventId::Mousedown, &header_drag_listener_);
            perf_strip_header_->AddEventListener(Rml::EventId::Dragstart, &header_drag_listener_);
            perf_strip_header_->AddEventListener(Rml::EventId::Drag, &header_drag_listener_);
            perf_strip_header_->AddEventListener(Rml::EventId::Dragend, &header_drag_listener_);
            perf_strip_header_->AddEventListener(Rml::EventId::Click, &click_listener_);
        }
        if (resize_handle_) {
            resize_handle_->AddEventListener(Rml::EventId::Dragstart, &resize_drag_listener_);
            resize_handle_->AddEventListener(Rml::EventId::Drag, &resize_drag_listener_);
            resize_handle_->AddEventListener(Rml::EventId::Dragend, &resize_drag_listener_);
        }
        if (filter_input_)
            filter_input_->AddEventListener(Rml::EventId::Change, &filter_listener_);
        if (filter_clear_)
            filter_clear_->AddEventListener(Rml::EventId::Click, &filter_clear_listener_);
        if (tabs_root_)
            tabs_root_->AddEventListener(Rml::EventId::Click, &tab_listener_);
        if (anno_filter_input_)
            anno_filter_input_->AddEventListener(Rml::EventId::Change, &anno_filter_listener_);
        if (anno_filter_clear_)
            anno_filter_clear_->AddEventListener(Rml::EventId::Click, &anno_filter_clear_listener_);
        if (timeline_element_) {
            timeline_element_->AddEventListener(Rml::EventId::Mousemove, &timeline_listener_);
            timeline_element_->AddEventListener(Rml::EventId::Dblclick, &timeline_listener_);
            timeline_element_->AddEventListener(Rml::EventId::Dragstart, &timeline_listener_);
            timeline_element_->AddEventListener(Rml::EventId::Dragend, &timeline_listener_);
        }
        if (mover_filter_)
            mover_filter_->AddEventListener(Rml::EventId::Change, &timeline_listener_);
        listeners_attached_ = true;
    }

    void VramHudOverlay::updateAnnoFilterClearVisibility() {
        if (anno_filter_clear_)
            anno_filter_clear_->SetClass("hidden", anno_filter_text_.empty());
    }

    void VramHudOverlay::onAnnoFilterChange(Rml::Event& event) {
        if (!anno_filter_input_)
            return;
        auto* input = dynamic_cast<Rml::ElementFormControlInput*>(anno_filter_input_);
        if (!input)
            return;
        const std::string value = input->GetValue();
        if (value == anno_filter_text_)
            return;
        anno_filter_text_ = value;
        anno_filter_text_lower_ = toLowerAscii(anno_filter_text_);
        updateAnnoFilterClearVisibility();
        applyAnnotations();
        event.StopPropagation();
    }

    void VramHudOverlay::onAnnoFilterClear() {
        if (anno_filter_text_.empty())
            return;
        anno_filter_text_.clear();
        anno_filter_text_lower_.clear();
        if (anno_filter_input_) {
            if (auto* input = dynamic_cast<Rml::ElementFormControlInput*>(anno_filter_input_))
                input->SetValue("");
        }
        updateAnnoFilterClearVisibility();
        applyAnnotations();
    }

    void VramHudOverlay::AnnoFilterListener::ProcessEvent(Rml::Event& event) {
        if (owner)
            owner->onAnnoFilterChange(event);
    }

    void VramHudOverlay::AnnoFilterClearListener::ProcessEvent(Rml::Event&) {
        if (owner)
            owner->onAnnoFilterClear();
    }

    void VramHudOverlay::TabListener::ProcessEvent(Rml::Event& event) {
        if (!owner)
            return;
        auto* target = event.GetTargetElement();
        while (target) {
            const auto key = target->GetAttribute<Rml::String>("data-vram-tab", "");
            if (!key.empty()) {
                owner->setActiveTab(std::string(key));
                event.StopPropagation();
                return;
            }
            target = target->GetParentNode();
        }
    }

    void VramHudOverlay::setActiveTab(std::string_view tab) {
        const std::string requested(tab);
        if (requested != "overview" && requested != "ledger" && requested != "allocations" &&
            requested != "annotations" && requested != "tree")
            return;
        if (active_tab_ == requested)
            return;
        active_tab_ = requested;
        refreshTabClasses();
        schedulePersistSave();
        persistNow();
        apply();
    }

    void VramHudOverlay::refreshTabClasses() {
        if (tabs_root_) {
            for (auto* el = tabs_root_->GetFirstChild(); el != nullptr; el = el->GetNextSibling()) {
                const auto key = el->GetAttribute<Rml::String>("data-vram-tab", "");
                el->SetClass("active", !key.empty() && key == active_tab_);
            }
        }
        if (panel_overview_)
            panel_overview_->SetClass("hidden", active_tab_ != "overview");
        if (panel_ledger_)
            panel_ledger_->SetClass(
                "hidden", active_tab_ != "ledger" || !state_.snapshot.enabled);
        if (panel_allocations_)
            panel_allocations_->SetClass(
                "hidden", active_tab_ != "allocations" || !state_.snapshot.enabled);
        if (panel_annotations_)
            panel_annotations_->SetClass(
                "hidden", active_tab_ != "annotations" || !state_.snapshot.enabled);
        if (panel_tree_)
            panel_tree_->SetClass("hidden", active_tab_ != "tree" || !state_.snapshot.enabled);
        if (tracking_off_)
            tracking_off_->SetClass("hidden", state_.snapshot.enabled);
    }

    void VramHudOverlay::updateFilterClearVisibility() {
        if (filter_clear_)
            filter_clear_->SetClass("hidden", filter_text_.empty());
    }

    void VramHudOverlay::setFilterText(std::string text) {
        if (text == filter_text_)
            return;
        filter_text_ = std::move(text);
        filter_text_lower_ = toLowerAscii(filter_text_);
        if (filter_input_) {
            if (auto* input = dynamic_cast<Rml::ElementFormControlInput*>(filter_input_))
                input->SetValue(Rml::String(filter_text_));
        }
        updateFilterClearVisibility();
        apply();
    }

    void VramHudOverlay::onFilterClear() {
        setFilterText({});
    }

    void VramHudOverlay::FilterClearListener::ProcessEvent(Rml::Event&) {
        if (owner)
            owner->onFilterClear();
    }

    void VramHudOverlay::applyPersistedGeometry() {
        if (!root_)
            return;
        const auto measured = root_->GetBox().GetSize(Rml::BoxArea::Border);
        if (size_w_ <= 0.0f && measured.x > 0.0f)
            size_w_ = measured.x;
        if (size_h_ <= 0.0f && measured.y > 0.0f)
            size_h_ = measured.y;
        if (sanitizeGeometry())
            schedulePersistSave();
        applyDisplayedGeometry();
    }

    Rml::Vector2f VramHudOverlay::displayExtent() const {
        if (!root_)
            return {};
        const bool compact = state_.perf_hud.visible && !state_.perf_hud.expanded;
        if (compact && perf_strip_)
            return perf_strip_->GetBox().GetSize(Rml::BoxArea::Border);
        const auto measured = root_->GetBox().GetSize(Rml::BoxArea::Border);
        const auto bounds = viewportSize(root_, document_, viewport_size_, has_viewport_geometry_);
        return {vram_hud_geometry::clampExtent(size_w_ > 0 ? size_w_ : measured.x, kMinHudWidthPx, bounds.x, 0),
                vram_hud_geometry::clampExtent(size_h_ > 0 ? size_h_ : measured.y, kMinHudHeightPx, bounds.y, 0)};
    }

    void VramHudOverlay::applyDisplayedGeometry() {
        if (!root_)
            return;
        const auto extent = displayExtent();
        const auto bounds = viewportSize(root_, document_, viewport_size_, has_viewport_geometry_);
        float x = vram_hud_geometry::clampPosition(pos_x_, extent.x, bounds.x);
        float y = vram_hud_geometry::clampPosition(pos_y_, extent.y, bounds.y);
        if (snap_corner_ >= 1 && snap_corner_ <= 4) {
            x = (snap_corner_ == 1 || snap_corner_ == 3) ? 0 : std::max(0.f, bounds.x - extent.x);
            y = snap_corner_ <= 2 ? 0 : std::max(0.f, bounds.y - extent.y);
        }
        if (dragging_resize_) {
            x = drag_start_pos_x_;
            y = drag_start_pos_y_;
        }
        if (x >= 0 && y >= 0) {
            root_->SetProperty("right", "auto");
            root_->SetProperty("left", std::format("{:.1f}px", x));
            root_->SetProperty("top", std::format("{:.1f}px", y));
        }
        if (extent.x > 0)
            root_->SetProperty("width", std::format("{:.1f}px", extent.x));
        if (extent.y > 0)
            root_->SetProperty("height", std::format("{:.1f}px", extent.y));
        displayed_extent_ = extent;
    }

    bool VramHudOverlay::initializeGeometryAfterLayout() {
        if (!root_ || !isVisible())
            return false;
        const auto bounds = viewportSize(
            root_, document_, viewport_size_, has_viewport_geometry_);
        if (bounds.x <= 0.0f || bounds.y <= 0.0f)
            return false;
        if (geometry_initialized_ && !geometry_dirty_ && displayExtent() == displayed_extent_)
            return false;
        applyPersistedGeometry();
        geometry_initialized_ = true;
        geometry_dirty_ = false;
        return true;
    }

    void VramHudOverlay::setViewportGeometry(const float origin_x,
                                             const float origin_y,
                                             const float width,
                                             const float height) {
        geometry_dirty_ = geometry_dirty_ || !has_viewport_geometry_ ||
                          viewport_origin_ != Rml::Vector2f(origin_x, origin_y) ||
                          viewport_size_ != Rml::Vector2f(std::max(0.0f, width), std::max(0.0f, height));
        viewport_origin_ = {origin_x, origin_y};
        viewport_size_ = {std::max(0.0f, width), std::max(0.0f, height)};
        has_viewport_geometry_ = true;
    }

    bool VramHudOverlay::sanitizeGeometry() {
        const float old_pos_x = pos_x_;
        const float old_pos_y = pos_y_;
        const float old_size_w = size_w_;
        const float old_size_h = size_h_;

        // Validate stored intent without consulting document-owned elements or
        // clamping it to a temporary viewport size or display mode.
        if (size_w_ > 0.0f || !std::isfinite(size_w_))
            size_w_ = vram_hud_geometry::clampExtent(size_w_, kMinHudWidthPx, 0, 0);
        if (size_h_ > 0.0f || !std::isfinite(size_h_))
            size_h_ = vram_hud_geometry::clampExtent(size_h_, kMinHudHeightPx, 0, 0);
        pos_x_ = vram_hud_geometry::clampPosition(pos_x_, 0, 0);
        pos_y_ = vram_hud_geometry::clampPosition(pos_y_, 0, 0);

        return old_pos_x != pos_x_ || old_pos_y != pos_y_ ||
               old_size_w != size_w_ || old_size_h != size_h_;
    }

    bool VramHudOverlay::setState(State state) {
        const auto language_generation = lfs::vis::app_store().language_generation.get();
        const bool language_changed = !has_language_generation_ ||
                                      language_generation != last_language_generation_;
        const bool effective_visible = state.visible || state.perf_hud.visible;
        const bool visibility_changed = last_visible_ != effective_visible;
        const bool data_changed = state.visible && last_sequence_ != state.snapshot.sequence;
        const bool tracking_off_summary = !state.visible && state.perf_hud.visible &&
                                          state.perf_hud.expanded && !state.snapshot.enabled;
        GpuMemoryInfo sampled_memory;
        const GpuMemoryInfo* sampled = nullptr;
        std::string summary_key;
        if (tracking_off_summary) {
            sampled_memory = cachedGpuMemory();
            sampled = &sampled_memory;
            summary_key = trackingOffSummaryKey(sampled_memory, state.snapshot.process.device_name);
        }
        const bool summary_changed = tracking_off_summary && summary_key != last_tracking_off_summary_key_;
        const bool perf_changed = last_perf_visible_ != state.perf_hud.visible ||
                                  last_perf_expanded_ != state.perf_hud.expanded ||
                                  last_tracking_off_summary_ != tracking_off_summary ||
                                  (tracking_off_summary ? summary_changed
                                                        : last_perf_snapshot_ != state.perf_hud.snapshot);
        state_ = std::move(state);
        if (!visibility_changed && !data_changed && !perf_changed && !language_changed)
            return false;
        if (language_changed) {
            last_language_generation_ = language_generation;
            has_language_generation_ = true;
            cached_iteration_text_.clear();
            cached_iteration_label_ = LOC("status.iteration_label");
            if (empty_row_) {
                empty_row_->SetInnerRML(
                    lfs::event::LocalizationManager::getInstance().get("toolbar.waiting_training_diagnostics"));
            }
        }
        last_visible_ = effective_visible;
        last_perf_visible_ = state_.perf_hud.visible;
        last_perf_expanded_ = state_.perf_hud.expanded;
        last_tracking_off_summary_ = tracking_off_summary;
        last_tracking_off_summary_key_ = tracking_off_summary ? std::move(summary_key) : std::string{};
        last_perf_snapshot_ = state_.perf_hud.snapshot;
        last_sequence_ = state_.snapshot.sequence;
        apply(sampled);
        return true;
    }

    bool VramHudOverlay::isDueForProcessSample(std::chrono::milliseconds interval) {
        const auto now = std::chrono::steady_clock::now();
        if (last_process_sample_ == std::chrono::steady_clock::time_point{} ||
            now - last_process_sample_ >= interval) {
            last_process_sample_ = now;
            return true;
        }
        return false;
    }

    void VramHudOverlay::apply(const GpuMemoryInfo* sampled) {
        if (!document_ || !root_)
            return;

        const bool visible = state_.visible || state_.perf_hud.visible;
        const bool compact = state_.perf_hud.visible && !state_.perf_hud.expanded;
        root_->SetClass("hidden", !visible);
        geometry_dirty_ = geometry_dirty_ || root_->IsClassSet("perf-hud-compact") != compact;
        root_->SetClass("perf-hud-compact", compact);
        root_->SetProperty(
            "pointer-events",
            vram_hud_geometry::pointerTargetEnabled(visible, compact, false) ? "auto" : "none");
        root_->SetProperty("opacity", std::format("{:.2f}", opacity_));
        if (!visible)
            return;

        applyCompactStrip(sampled);
        if (sparkline_tick_due()) {
            pushSparklineSample();
            pushTimelineSample();
        }
        applySparklines();
        if (perf_strip_) {
            perf_strip_->SetClass("hidden", !state_.perf_hud.visible || state_.perf_hud.expanded);
            perf_strip_->SetProperty("display", compact ? "flex" : "none");
            perf_strip_->SetProperty(
                "pointer-events",
                vram_hud_geometry::pointerTargetEnabled(visible, compact, true) ? "auto" : "none");
        }
        if (perf_card_) {
            perf_card_->SetClass("hidden", compact);
            perf_card_->SetProperty("display", compact ? "none" : "flex");
        }

        if (!state_.visible) {
            if (!compact && state_.perf_hud.visible) {
                refreshTabClasses();
                const auto memory = sampled != nullptr ? *sampled : cachedGpuMemory();
                applySummary(memory, memory.process_valid ? memory.process_used : 0, memory.total);
            }
            return;
        }

        refreshTabClasses();
        applyTimeline();

        const auto& s = state_.snapshot;
        const auto memory = cachedGpuMemory();
        const auto process_used = memory.process_valid ? memory.process_used : 0;
        const auto process_total = memory.total > 0 ? memory.total : bestProcessTotal(s);

        if (iteration_label_) {
            setText(iteration_label_, cached_iteration_text_,
                    std::format("{} {}", cached_iteration_label_, lfs::core::format_count(s.iteration)));
        }

        if (throughput_label_) {
            std::string text;
            if (s.iter_per_second > 0.0) {
                text = std::format("{:.1f} iter/s", s.iter_per_second);
                if (s.iter_ms_p95 > 0.0)
                    text += std::format(" · p95 {:.1f} ms", s.iter_ms_p95);
            }
            throughput_label_->SetClass("hidden", text.empty());
            if (!text.empty())
                setText(throughput_label_, cached_throughput_text_, std::move(text));
        }

        applySummary(memory, process_used, process_total);
        snapshot_paths_.clear();
        if (active_tab_ == "ledger" && s.enabled)
            applyLedger();
        applyCounters();
        applyAllocations();
        applyAnnotations();

        if (!default_collapse_applied_ && !s.tree.empty()) {
            primeDefaultCollapse();
            default_collapse_applied_ = true;
            schedulePersistSave();
        }

        applyTree(process_used);
    }

    void VramHudOverlay::applyCompactStrip(const GpuMemoryInfo* sampled) {
        if (!state_.perf_hud.visible || !state_.perf_hud.snapshot)
            return;
        const auto& s = *state_.perf_hud.snapshot;
        const auto ratio = [](std::size_t value, std::size_t total) {
            return total == 0 ? 0.0f : std::clamp(100.0f * static_cast<float>(value) / static_cast<float>(total), 0.0f, 100.0f);
        };
        const auto percent = [](float value) { return std::clamp(value, 0.0f, 100.0f); };
        const auto set_width = [](Rml::Element* element, const float value) {
            if (element)
                element->SetProperty("width", std::format("{:.2f}%", value));
        };
        const auto set_threshold = [](Rml::Element* element, const float value) {
            if (!element)
                return;
            element->SetClass("warn", value >= 80.0f && value < 92.0f);
            element->SetClass("crit", value >= 92.0f);
        };
        const auto memory = sampled != nullptr ? *sampled : cachedGpuMemory();
        const auto process_bytes = memory.process_valid ? memory.process_used : 0;
        const auto total_bytes = memory.total > 0 ? memory.total : s.vram_total_bytes;
        const auto device_bytes = memory.total > 0 ? memory.total_used : s.vram_used_bytes;
        const auto vram_process = ratio(process_bytes, total_bytes);
        const auto vram_used = ratio(device_bytes, total_bytes);
        set_width(perf_vram_process_, vram_process);
        set_width(perf_vram_other_, std::max(0.0f, vram_used - vram_process));
        set_width(perf_vram_free_, std::max(0.0f, 100.0f - vram_used));
        set_threshold(perf_vram_process_, vram_used);
        if (perf_vram_value_)
            perf_vram_value_->SetInnerRML(std::format("{} / {}{}{}",
                                                      memory.process_valid ? formatBytes(process_bytes) : "—",
                                                      memory.device_estimated ? "≈" : "",
                                                      formatBytes(total_bytes),
                                                      memory.process_over_budget
                                                          ? std::format(" ({})", LOC("ui.vram_over_budget"))
                                                          : ""));
        if (perf_vram_value_)
            perf_vram_value_->SetAttribute("title", LOC(memory.process_valid
                                                            ? "ui.vram_process_nvml_tooltip"
                                                            : "ui.vram_process_unavailable_tooltip"));
        if (perf_vram_badge_) {
            const char* icon = "\xE2\x80\x93";
            if (s.ledger_valid)
                icon = s.ledger_over ? kOverIcon : (s.ledger_closed ? kGoodIcon : kFlagIcon);
            setRawRml(perf_vram_badge_, cached_vram_badge_, std::string(icon));
        }

        const auto ram_process = ratio(s.ram_process_bytes, s.ram_total_bytes);
        const auto ram_used = ratio(s.ram_used_bytes, s.ram_total_bytes);
        set_width(perf_ram_process_, ram_process);
        set_width(perf_ram_other_, std::max(0.0f, ram_used - ram_process));
        set_width(perf_ram_free_, std::max(0.0f, 100.0f - ram_used));
        set_threshold(perf_ram_process_, ram_used);
        if (perf_ram_value_)
            perf_ram_value_->SetInnerRML(std::format("{} / {}", formatBytes(s.ram_used_bytes),
                                                     formatBytes(s.ram_total_bytes)));

        const auto gpu = s.gpu_utilization_valid ? percent(s.gpu_utilization_percent) : 0.0f;
        const auto cpu = s.cpu_valid ? percent(s.process_cpu_percent) : 0.0f;
        set_width(perf_gpu_fill_, gpu);
        set_width(perf_cpu_fill_, cpu);
        // Utilization is not pressure — never paint GPU/CPU meters as warn/crit.
        if (perf_gpu_fill_) {
            perf_gpu_fill_->SetClass("warn", false);
            perf_gpu_fill_->SetClass("crit", false);
        }
        if (perf_cpu_fill_) {
            perf_cpu_fill_->SetClass("warn", false);
            perf_cpu_fill_->SetClass("crit", false);
        }
        if (perf_gpu_value_)
            perf_gpu_value_->SetInnerRML(s.gpu_utilization_valid ? std::format("{:.0f}%", gpu) : "--");
        if (perf_cpu_value_)
            perf_cpu_value_->SetInnerRML(s.cpu_valid ? std::format("{:.0f}%", cpu) : "--");
        if (perf_rate_) {
            const std::string rate_text = std::format(
                "{} {:.0f} · {} {:.0f} {}", LOC("status_bar.ui"), s.ui_fps,
                LOC("status_bar.view"), s.rate, LOC("status.fps"));
            perf_rate_->SetInnerRML(rate_text);
        }

        if (perf_core_strip_) {
            std::string bars;
            const std::size_t bucket_count = std::min<std::size_t>(32, s.per_core_cpu_percent.size());
            if (bucket_count > 0) {
                bars.reserve(bucket_count * 64);
                for (std::size_t i = 0; i < bucket_count; ++i) {
                    const auto begin = i * s.per_core_cpu_percent.size() / bucket_count;
                    const auto end = std::max(begin + 1,
                                              (i + 1) * s.per_core_cpu_percent.size() / bucket_count);
                    float peak = 0.0f;
                    for (std::size_t j = begin; j < end && j < s.per_core_cpu_percent.size(); ++j)
                        peak = std::max(peak, s.per_core_cpu_percent[j]);
                    bars += std::format("<span class=\"perf-hud-core-bar\" style=\"height:{:.1f}%\"></span>",
                                        percent(peak));
                }
            }
            perf_core_strip_->SetInnerRML(bars);
        }
    }

    bool VramHudOverlay::sparkline_tick_due() const noexcept {
        if (!state_.perf_hud.visible && !(state_.visible && state_.snapshot.enabled))
            return false;
        if (last_sparkline_sample_ == std::chrono::steady_clock::time_point{})
            return true;
        return std::chrono::steady_clock::now() - last_sparkline_sample_ >= std::chrono::seconds(1);
    }

    void VramHudOverlay::pushSparklineSample() {
        last_sparkline_sample_ = std::chrono::steady_clock::now();
        if (!state_.perf_hud.snapshot)
            return;
        const auto& s = *state_.perf_hud.snapshot;
        const auto ratio = [](std::size_t value, std::size_t total) {
            return total == 0
                       ? 0.0f
                       : std::clamp(100.0f * static_cast<float>(value) /
                                        static_cast<float>(total),
                                    0.0f, 100.0f);
        };
        spark_vram_hist_[spark_write_] = ratio(s.vram_process_bytes, s.vram_total_bytes);
        spark_ram_hist_[spark_write_] = ratio(s.ram_process_bytes, s.ram_total_bytes);
        spark_gpu_hist_[spark_write_] =
            s.gpu_utilization_valid ? std::clamp(s.gpu_utilization_percent, 0.0f, 100.0f) : 0.0f;
        spark_cpu_hist_[spark_write_] =
            s.cpu_valid ? std::clamp(s.process_cpu_percent, 0.0f, 100.0f) : 0.0f;
        spark_write_ = (spark_write_ + 1) % kSparklineSamples;
        if (spark_count_ < kSparklineSamples)
            ++spark_count_;
        last_sparkline_sample_ = std::chrono::steady_clock::now();
        cached_spark_vram_.clear();
        cached_spark_ram_.clear();
        cached_spark_gpu_.clear();
        cached_spark_cpu_.clear();
    }

    void VramHudOverlay::pushTimelineSample() {
        if (!state_.visible || !state_.snapshot.enabled ||
            !state_.snapshot.process.process_memory_valid)
            return;
        const auto now = std::chrono::system_clock::now().time_since_epoch();
        const auto epoch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
        const auto was_empty = timeline_.points().empty();
        timeline_.push(state_.snapshot, epoch_ms);
        const auto breakdown = lfs::diagnostics::buildVramOwnerBreakdown(
            state_.snapshot, state_.snapshot.process.shared_scratch_bytes > 0);
        const auto display_bytes = lfs::diagnostics::displayVramOwnerBytes(breakdown);
        if (was_empty) {
            baseline_bytes_ = display_bytes;
            for (const auto& row : breakdown.rows)
                baseline_rows_[row.scope + "\x1f" + row.label] = row.bytes;
        }
        if (breakdown.process_bytes >= peak_process_) {
            peak_process_ = breakdown.process_bytes;
            peak_bytes_ = display_bytes;
            peak_splats_ = state_.snapshot.training_state.live_splats;
            peak_gt_tile_bytes_ = 0;
            for (const auto& row : state_.snapshot.rows) {
                if (row.scope == "train.inputs" && row.label == "gt_tile")
                    peak_gt_tile_bytes_ = row.live_bytes;
            }
        }
        for (std::size_t i = 0; i < category_peaks_.size(); ++i)
            category_peaks_[i] = std::max(category_peaks_[i], display_bytes[i]);
        splat_history_.push_back(state_.snapshot.training_state.live_splats);
        if (splat_history_.size() > 60)
            splat_history_.pop_front();
        for (const auto& row : breakdown.rows) {
            auto& history = mover_history_[row.scope + "\x1f" + row.label];
            history.push_back(row.bytes);
            if (history.size() > 60)
                history.pop_front();
        }
    }

    void VramHudOverlay::applyTimeline() {
        if (!state_.snapshot.enabled)
            return;
        const auto points = timeline_.points();
        if (points.empty() || points.back().epoch_ms == last_timeline_rendered_ms_)
            return;
        last_timeline_rendered_ms_ = points.back().epoch_ms;
        const auto start_ms = window_seconds_ > 0
                                  ? points.back().epoch_ms - static_cast<std::int64_t>(window_seconds_) * 1000
                                  : points.front().epoch_ms;
        auto first = std::lower_bound(points.begin(), points.end(), start_ms,
                                      [](const auto& point, std::int64_t ms) {
                                          return point.epoch_ms < ms;
                                      });
        if (first == points.end())
            first = points.end() - 1;
        const auto visible = std::span{&*first, static_cast<std::size_t>(points.end() - first)};
        const auto ceiling = lfs::diagnostics::vramTimelineAxisMax(visible, device_scale_);
        if (timeline_axis_) {
            std::string labels;
            for (int n = 4; n >= 0; --n)
                labels += std::format("<span>{}</span>", formatBytes(ceiling * n / 4));
            timeline_axis_->SetInnerRML(labels);
        }
        const auto axis_start = iteration_axis_ ? first->iteration : first->epoch_ms;
        const auto axis_end = iteration_axis_ ? points.back().iteration : points.back().epoch_ms;
        const auto axis_span = std::max<std::int64_t>(1, static_cast<std::int64_t>(axis_end) - axis_start);
        if (timeline_x_axis_) {
            std::string labels;
            for (int n = 0; n <= 4; ++n) {
                const auto value = static_cast<std::int64_t>(axis_start) + axis_span * n / 4;
                if (iteration_axis_) {
                    labels += std::format("<span>{}</span>", value);
                } else {
                    const auto elapsed = std::max<std::int64_t>(0, (value - points.front().epoch_ms) / 1000);
                    labels += elapsed >= 3600
                                  ? std::format("<span>{}:{:02}</span>", elapsed / 3600, (elapsed / 60) % 60)
                                  : std::format("<span>{}:{:02}</span>", elapsed / 60, elapsed % 60);
                }
            }
            timeline_x_axis_->SetInnerRML(labels);
        }
        if (timeline_capacity_)
            timeline_capacity_->SetInnerRML(std::format("{} {}{}", LOC("ui.vram_device_capacity"),
                                                        formatBytes(points.back().capacity_bytes),
                                                        points.back().capacity_bytes > ceiling ? " ↑" : ""));
        if (timeline_capacity_)
            timeline_capacity_->SetAttribute("title", LOC(cachedGpuMemory().device_estimated
                                                              ? "ui.vram_device_cuda_tooltip"
                                                              : "ui.vram_device_nvml_tooltip"));
        if (auto* scale = document_->GetElementById("vram-hud-scale-toggle"))
            scale->SetInnerRML(device_scale_ ? LOC("ui.vram_scale_device") : LOC("ui.vram_scale_fit"));
        if (panel_overview_) {
            if (auto* frame = document_->GetElementById("vram-hud-timeline-frame")) {
                const auto height = std::max(220.f, panel_overview_->GetBox().GetSize().y * .48f);
                frame->SetProperty("height", std::format("{:.0f}px", height));
            }
        }
        if (timeline_markers_ && timeline_element_) {
            std::string markup;
            const auto width = timeline_element_->GetBox().GetSize().x;
            float last_x = -40.f;
            std::size_t count = 0;
            std::string details;
            const auto marker_spacing = std::max(6.f, width / 10.f);
            auto flush = [&] {
                if (!count)
                    return;
                std::string escaped;
                escapeRmlInto(escaped, details);
                markup += std::format("<span class=\"vram-hud-marker\" style=\"left:{:.1f}%\" title=\"{}\">{}</span>",
                                      100.f * last_x / std::max(1.f, width), escaped,
                                      count == 1 ? "◆" : std::to_string(count));
            };
            for (const auto& marker : timeline_.markers()) {
                if (marker.epoch_ms < first->epoch_ms || marker.epoch_ms > points.back().epoch_ms)
                    continue;
                const auto value = iteration_axis_ ? marker.iteration : marker.epoch_ms;
                const auto x = width * static_cast<float>(static_cast<std::int64_t>(value) - axis_start) /
                               static_cast<float>(axis_span);
                if (x - last_x >= marker_spacing) {
                    flush();
                    last_x = x;
                    count = 0;
                    details.clear();
                }
                if (count++)
                    details += " | ";
                details += marker.kind + ": " + marker.text;
            }
            flush();
            timeline_markers_->SetInnerRML(markup);
        }
        if (timeline_element_) {
            timeline_element_->setVisibleMask(visible_categories_);
            timeline_element_->setWindowSeconds(window_seconds_);
            timeline_element_->setIterationAxis(iteration_axis_);
            timeline_element_->setDeviceScale(device_scale_);
            timeline_element_->setData(points);
            timeline_element_->setMarkers({timeline_.markers().begin(), timeline_.markers().end()});
        }
        if (mini_timeline_element_) {
            mini_timeline_element_->setCompact(true);
            mini_timeline_element_->setWindowSeconds(60);
            mini_timeline_element_->setData(points);
        }
        const auto breakdown = lfs::diagnostics::buildVramOwnerBreakdown(
            state_.snapshot, state_.snapshot.process.shared_scratch_bytes > 0);
        const auto display_bytes = lfs::diagnostics::displayVramOwnerBytes(breakdown);
        const auto& loc = lfs::event::LocalizationManager::getInstance();
        if (timeline_legend_) {
            std::string markup;
            for (std::size_t i = 0; i < kOwnerKeys.size(); ++i) {
                const auto name = loc.get(kOwnerKeys[i]);
                markup += std::format("<button data-vram-owner=\"{}\" class=\"vram-hud-legend-chip{}\" title=\"{}\"><span class=\"vram-hud-legend-swatch vram-hud-owner-{}\"></span><span>{}</span><b>{}</b></button>",
                                      i, (visible_categories_ & (1u << i)) ? "" : " muted", name,
                                      i, name, formatBytes(static_cast<std::size_t>(display_bytes[i])));
            }
            timeline_legend_->SetInnerRML(markup);
        }

        const auto unknown = display_bytes[static_cast<std::size_t>(lfs::diagnostics::VramOwner::Unattributed)];
        const auto slack = display_bytes[static_cast<std::size_t>(lfs::diagnostics::VramOwner::Slack)];
        std::string badges;
        if (breakdown.over_attributed)
            badges += std::string(LOC("ui.vram_over_attributed")) + " ";
        else if (unknown > 256ll * 1024 * 1024 ||
                 (points.size() >= 60 && unknown - points[points.size() - 60].bytes.back() > 64ll * 1024 * 1024))
            badges += std::string(LOC("ui.vram_unattributed")) + " ";
        if (breakdown.process_bytes && slack > static_cast<std::int64_t>(breakdown.process_bytes / 4))
            badges += std::string(LOC("ui.vram_slack")) + " ";
        const bool flat_splats = splat_history_.size() >= 30 &&
                                 *std::max_element(splat_history_.begin(), splat_history_.end()) -
                                         *std::min_element(splat_history_.begin(), splat_history_.end()) <=
                                     std::max<std::size_t>(1, splat_history_.back() / 100);
        for (const auto& [_, history] : mover_history_) {
            if (flat_splats && history.size() >= 30 &&
                history.back() >= history.front() + 64ull * 1024 * 1024 &&
                std::is_sorted(history.begin(), history.end())) {
                badges += std::string(LOC("ui.vram_possible_leak"));
                break;
            }
        }
        if (health_)
            health_->SetInnerRML(badges);
        if (strip_health_)
            strip_health_->SetInnerRML(badges);

        if (peak_root_) {
            peak_root_->SetClass("hidden", peak_collapsed_);
            std::string bar = "<div class=\"vram-hud-peak-bar\">";
            for (std::size_t i = 0; i < kOwnerKeys.size(); ++i) {
                if (peak_bytes_[i] <= 0 || peak_process_ == 0)
                    continue;
                bar += std::format("<span class=\"vram-hud-peak-segment vram-hud-owner-{}\" style=\"width:{:.2f}%\"></span>",
                                   i, 100.0 * static_cast<double>(peak_bytes_[i]) / static_cast<double>(peak_process_));
            }
            bar += "</div>";
            for (std::size_t i = 0; i < kOwnerKeys.size(); ++i) {
                if (category_peaks_[i] <= 0)
                    continue;
                bar += std::format("<div class=\"vram-hud-peak-row\"><span>{}</span><span class=\"vram-hud-peak-value\">{} / {}</span></div>",
                                   loc.get(kOwnerKeys[i]),
                                   formatBytes(static_cast<std::size_t>(std::max<std::int64_t>(0, peak_bytes_[i]))),
                                   formatBytes(static_cast<std::size_t>(category_peaks_[i])));
            }
            if (peak_splats_) {
                const auto persistent = peak_bytes_[0] + peak_bytes_[1];
                bar += std::format("<div class=\"vram-hud-peak-row\"><span>{}</span><span class=\"vram-hud-peak-value\">{:.1f}</span></div>",
                                   LOC("ui.vram_per_splat"),
                                   static_cast<double>(persistent) / peak_splats_);
            }
            if (peak_gt_tile_bytes_) {
                // The training tile is RGB float32 here; its sampled byte size
                // gives the pixel count without a new training hot-path gauge.
                const auto mp = static_cast<double>(peak_gt_tile_bytes_) / 12'000'000.0;
                const auto image_scale = peak_bytes_[2] + peak_bytes_[3];
                bar += std::format("<div class=\"vram-hud-peak-row\"><span>{}</span><span class=\"vram-hud-peak-value\">{:.1f}</span></div>",
                                   LOC("ui.vram_per_megapixel"),
                                   static_cast<double>(image_scale) / (1024.0 * 1024.0 * mp));
            }
            peak_root_->SetInnerRML(bar);
        }

        if (movers_root_) {
            movers_root_->SetClass("hidden", movers_collapsed_);
            std::vector<std::pair<std::int64_t, const lfs::diagnostics::VramOwnerRow*>> movers;
            for (const auto& row : breakdown.rows) {
                const auto key = row.scope + "\x1f" + row.label;
                if (!mover_filter_text_.empty() && key.find(mover_filter_text_) == std::string::npos)
                    continue;
                const auto old = baseline_rows_.find(key);
                const auto prior = old == baseline_rows_.end() ? 0 : old->second;
                movers.emplace_back(static_cast<std::int64_t>(row.bytes) -
                                        static_cast<std::int64_t>(prior),
                                    &row);
            }
            std::sort(movers.begin(), movers.end(), [](const auto& a, const auto& b) {
                return a.first > b.first;
            });
            std::string markup = std::format("<div class=\"vram-hud-mover-row vram-hud-mover-head\"><span class=\"vram-hud-mover-name\"></span><span class=\"vram-hud-mover-spark\"></span><span class=\"vram-hud-mover-number\">{}</span><span class=\"vram-hud-mover-number\">{}</span><span class=\"vram-hud-mover-number\">{}</span></div>",
                                             LOC("ui.vram_live"), LOC("ui.vram_delta"), LOC("ui.vram_peak"));
            for (std::size_t i = 0; i < std::min<std::size_t>(12, movers.size()); ++i) {
                const auto* row = movers[i].second;
                std::string label;
                escapeRmlInto(label, row->scope + "/" + row->label);
                const auto history_it = mover_history_.find(row->scope + "\x1f" + row->label);
                std::string spark;
                if (history_it != mover_history_.end() && !history_it->second.empty()) {
                    const auto& history = history_it->second;
                    const auto high = std::max<std::size_t>(1, *std::max_element(history.begin(), history.end()));
                    spark = "<span class=\"vram-hud-mover-spark\">";
                    const auto first = history.size() > 20 ? history.size() - 20 : 0;
                    for (std::size_t n = first; n < history.size(); ++n)
                        spark += std::format("<span style=\"height:{:.0f}%\"></span>",
                                             100.0 * static_cast<double>(history[n]) / high);
                    spark += "</span>";
                }
                const auto delta_class = movers[i].first > 0   ? "vram-hud-delta-positive"
                                         : movers[i].first < 0 ? "vram-hud-delta-negative"
                                                               : "";
                markup += std::format("<div class=\"vram-hud-mover-row\" data-vram-owner=\"{}\"><span class=\"vram-hud-mover-name\" title=\"{}\">{}</span>{}<span class=\"vram-hud-mover-number\">{}</span><span class=\"vram-hud-mover-number {}\">{}</span><span class=\"vram-hud-mover-number\">{}</span></div>",
                                      static_cast<unsigned int>(row->owner), label, label, spark,
                                      formatBytes(row->bytes), delta_class,
                                      formatSignedBytes(movers[i].first), formatBytes(row->peak_bytes));
            }
            movers_root_->SetInnerRML(markup);
        }
    }

    void VramHudOverlay::applySparklines() {
        if (!state_.perf_hud.visible || spark_count_ == 0)
            return;

        const auto render_series = [&](Rml::Element* root, std::string& cache,
                                       const std::array<float, kSparklineSamples>& hist) {
            if (!root)
                return;
            std::string rml;
            rml.reserve(spark_count_ * 72);
            const std::size_t start =
                spark_count_ < kSparklineSamples ? 0
                                                 : spark_write_;
            for (std::size_t i = 0; i < spark_count_; ++i) {
                const float value = hist[(start + i) % kSparklineSamples];
                rml += std::format(
                    "<span class=\"histogram-bar-fill\" style=\"height:{:.1f}%\"></span>",
                    value);
            }
            if (cache == rml)
                return;
            cache = rml;
            root->SetInnerRML(cache);
        };

        render_series(spark_vram_root_, cached_spark_vram_, spark_vram_hist_);
        render_series(spark_ram_root_, cached_spark_ram_, spark_ram_hist_);
        render_series(spark_gpu_root_, cached_spark_gpu_, spark_gpu_hist_);
        render_series(spark_cpu_root_, cached_spark_cpu_, spark_cpu_hist_);
    }

    void VramHudOverlay::applySummary(const GpuMemoryInfo& memory, std::size_t process_used,
                                      std::size_t process_total) {
        const auto& s = state_.snapshot;

        const auto write = [&](std::string_view key, std::string value, std::string extra = {}) {
            auto it = summary_by_key_.find(std::string(key));
            if (it == summary_by_key_.end())
                return;
            setRawRml(it->second.value, it->second.cached_text,
                      buildSummaryRowValueRml(value, extra));
        };

        write("process", memory.process_valid ? formatBytes(process_used) : "—",
              memory.process_over_budget ? LOC("ui.vram_over_budget")
                                         : (memory.process_valid ? formatPercent(process_used, process_total) : ""));
        if (auto it = summary_by_key_.find("process"); it != summary_by_key_.end())
            it->second.value->SetAttribute("title", LOC(memory.process_valid
                                                            ? "ui.vram_process_nvml_tooltip"
                                                            : "ui.vram_process_unavailable_tooltip"));
        write("cuda_context", formatBytes(memory.total_used),
              formatPercent(memory.total_used, memory.total));
        if (s.enabled) {
            write("cuda_pool_used",
                  formatBytes(s.process.cuda_pool_valid ? s.process.cuda_pool_used : 0));
            write("cuda_pool_reserved",
                  formatBytes(s.process.cuda_pool_valid ? s.process.cuda_pool_reserved : 0));
            write("cuda_pool_fragmentation",
                  formatBytes(s.process.cuda_pool_valid ? s.process.cuda_pool_fragmentation : 0));
            write("pinned_host", formatBytes(s.process.pinned_host_used),
                  std::format("{} cached / {} peak",
                              formatBytes(s.process.pinned_host_cached),
                              formatBytes(s.process.pinned_host_peak)));
            write("vulkan_blocks", formatBytes(s.process.vulkan_vma_block_bytes));
            write("allocator_peak", formatBytes(s.accounted_peak_bytes));
            write("events", std::format("{} alloc / {} free", lfs::core::format_count(s.allocation_events), lfs::core::format_count(s.free_events)));
            write("iter_events",
                  std::format("{} alloc / {} free", lfs::core::format_count(s.iter_allocation_events), lfs::core::format_count(s.iter_free_events)));
        } else {
            for (const auto& spec : kSummaryRows) {
                if (spec.key != "process" && spec.key != "cuda_context")
                    write(spec.key, "—");
            }
        }

        if (device_label_) {
            setText(device_label_, cached_device_text_,
                    displayedDeviceName(s.process.device_name, memory.device_name));
        }
    }

    void VramHudOverlay::applyLedger() {
        if (!document_ || !ledger_rows_root_)
            return;

        using lfs::diagnostics::AttributionState;
        using lfs::diagnostics::LedgerClosureState;
        using lfs::diagnostics::VramLedgerNode;

        const auto ledger = lfs::diagnostics::buildLiveLedger(state_.snapshot);
        if (!ledger_default_collapse_applied_) {
            primeDefaultLedgerCollapse(ledger);
            ledger_default_collapse_applied_ = true;
        }

        setText(ledger_process_, cached_ledger_process_,
                std::format("{} VRAM · {}", LOC("ui.perf_this_process"),
                            formatBytes(ledger.process_used_bytes)));
        setText(ledger_attributed_, cached_ledger_attributed_,
                std::format("{} {}", LOC("ui.perf_ledger_attributed"),
                            formatBytes(ledger.attributed_bytes)));

        const std::size_t residual_magnitude =
            lfs::diagnostics::signed_byte_magnitude(ledger.residual.signed_residual_bytes);
        const char* residual_key = ledger.closure == LedgerClosureState::Over
                                       ? "ui.perf_ledger_over"
                                       : "ui.perf_ledger_gap";
        setText(ledger_residual_, cached_ledger_residual_,
                std::format("{} {}", LOC(residual_key), formatBytes(residual_magnitude)));
        setText(ledger_epsilon_, cached_ledger_epsilon_,
                std::format("\xCE\xB5 {}", formatBytes(ledger.epsilon_bytes)));

        const char* closure_key = "ui.perf_ledger_closes";
        if (ledger.closure == LedgerClosureState::Gap)
            closure_key = "ui.perf_ledger_gap";
        else if (ledger.closure == LedgerClosureState::Over)
            closure_key = "ui.perf_ledger_over";
        std::string closure = closureGlyph(ledger.closure);
        closure += ' ';
        escapeRmlInto(closure, LOC(closure_key));
        setRawRml(ledger_closure_, cached_ledger_closure_, std::move(closure));
        if (ledger_closure_) {
            ledger_closure_->SetAttribute(
                "class", Rml::String(std::format("perf-hud-ledger-closure {}",
                                                 closureClass(ledger.closure))));
        }

        if (ledger_over_banner_) {
            ledger_over_banner_->SetClass("hidden", ledger.closure != LedgerClosureState::Over);
            if (ledger.closure == LedgerClosureState::Over) {
                setText(ledger_over_banner_, cached_ledger_over_banner_,
                        std::format("{} · +{}", LOC("ui.perf_ledger_over"),
                                    formatBytes(ledger.residual.over_claim_bytes)));
            }
        }

        struct VisibleLedgerNode {
            const VramLedgerNode* node = nullptr;
            std::string path;
            std::size_t parent_bytes = 0;
            std::size_t depth = 0;
            bool collapsed = false;
        };
        std::vector<VisibleLedgerNode> visible;

        const auto collect_paths = [&](auto&& self,
                                       const VramLedgerNode& node,
                                       const std::string& path) -> void {
            snapshot_paths_.insert(path);
            for (const auto& child : node.children)
                self(self, child, path + "/" + child.name);
        };
        const auto collect_visible = [&](auto&& self,
                                         const VramLedgerNode& node,
                                         std::string path,
                                         const std::size_t parent_bytes,
                                         const std::size_t depth) -> void {
            const bool collapsed = !node.children.empty() && collapsed_paths_.contains(path);
            visible.push_back({&node, std::move(path), parent_bytes, depth, collapsed});
            if (collapsed)
                return;
            const auto child_parent = node.measured_bytes;
            const std::string parent_path = visible.back().path;
            for (const auto& child : node.children)
                self(self, child, parent_path + "/" + child.name, child_parent, depth + 1);
        };

        for (const auto& root : ledger.roots) {
            const auto path = std::format("ledger/{}/{}",
                                          static_cast<unsigned>(root.root_id), root.name);
            collect_paths(collect_paths, root, path);
            collect_visible(collect_visible, root, path, ledger.process_used_bytes, 0);
        }

        while (ledger_rows_.size() > visible.size()) {
            ledger_rows_root_->RemoveChild(ledger_rows_.back().row);
            ledger_rows_.pop_back();
        }
        while (ledger_rows_.size() < visible.size()) {
            auto row_ptr = document_->CreateElement("div");
            auto* row_element = ledger_rows_root_->AppendChild(std::move(row_ptr));
            LedgerRowElements row{};
            row.row = row_element;
            row.name_cell = createSpan(document_, row_element, "perf-hud-ledger-name-cell");
            row.toggle = createSpan(document_, row.name_cell, "perf-hud-ledger-toggle");
            row.name = createSpan(document_, row.name_cell, "perf-hud-ledger-name");
            row.note = createSpan(document_, row.name_cell, "perf-hud-ledger-note");
            auto* share = createSpan(document_, row_element, "perf-hud-ledger-share");
            row.share_fill = createSpan(document_, share, "perf-hud-ledger-share-fill");
            row.disclosure = createSpan(document_, row_element, "perf-hud-ledger-disclosure");
            row.allocated = createSpan(document_, row_element, "perf-hud-ledger-allocated");
            row.badge = createSpan(document_, row_element, "perf-hud-ledger-badge");
            ledger_rows_.push_back(std::move(row));
        }

        for (std::size_t i = 0; i < visible.size(); ++i) {
            const auto& item = visible[i];
            const auto& node = *item.node;
            auto& row = ledger_rows_[i];

            std::string classes = "perf-hud-ledger-row ";
            classes += closureClass(node.closure);
            if (item.depth == 0)
                classes += " root";
            if (!node.children.empty())
                classes += " has-children";
            if (item.collapsed)
                classes += " is-collapsed";
            if (node.state == AttributionState::Nested)
                classes += " nested";
            else if (node.state == AttributionState::Unjustified)
                classes += " unjustified";

            bool estimate = false;
            const bool degenerate = node.has_required &&
                                    node.name == "fastgs_raster_live" &&
                                    node.required_bytes == node.measured_bytes;
            if (node.has_required && node.required_bytes > 0) {
                const double ratio = static_cast<double>(node.measured_bytes) /
                                     static_cast<double>(node.required_bytes);
                constexpr double kEstimateFactors[] = {1.2, 1.25, 1.5, 2.0};
                estimate = std::any_of(
                    std::begin(kEstimateFactors), std::end(kEstimateFactors),
                    [ratio](const double factor) { return std::abs(ratio / factor - 1.0) <= 0.02; });
                if (estimate)
                    classes += " estimate";
                else if (node.measured_bytes == node.required_bytes)
                    classes += " exact";
                else if (node.measured_bytes > node.required_bytes)
                    classes += " slack";
                else
                    classes += " over-budget";
            }
            if (degenerate)
                classes += " degenerate";
            applyRowClasses(row.row, row.cached_classes, std::move(classes));

            if (!node.children.empty()) {
                row.row->SetAttribute("data-vram-node", Rml::String(item.path));
                row.toggle->SetAttribute("data-vram-node", Rml::String(item.path));
            } else {
                row.row->RemoveAttribute("data-vram-node");
                row.toggle->RemoveAttribute("data-vram-node");
            }

            std::string padding = std::format("padding-left: {}dp;", item.depth * kRowIndentPx);
            if (row.cached_padding != padding) {
                row.cached_padding = std::move(padding);
                row.name_cell->SetAttribute("style", Rml::String(row.cached_padding));
            }
            const char* toggle = node.children.empty()
                                     ? " "
                                     : (item.collapsed ? "\xE2\x96\xB6" : "\xE2\x96\xBC");
            if (row.cached_toggle != toggle) {
                row.cached_toggle = toggle;
                row.toggle->SetInnerRML(Rml::String(toggle));
            }

            setText(row.name, row.cached_name, std::string(node.name));
            // Map stable English tokens from the ledger model onto locale keys (S9).
            std::string note_text = node.note;
            if (node.note == "retention")
                note_text = std::string(LOC("ui.perf_retention"));
            else if (node.note == "reclaimable")
                note_text = std::string(LOC("ui.perf_reclaimable"));
            else if (node.note == "untracked")
                note_text = std::string(LOC("ui.perf_untracked"));
            setText(row.note, row.cached_note, std::move(note_text));

            const double share = item.parent_bytes == 0
                                     ? 0.0
                                     : std::min(100.0, 100.0 * static_cast<double>(node.measured_bytes) /
                                                           static_cast<double>(item.parent_bytes));
            std::string share_width = std::format("width: {:.2f}%;", share);
            if (row.cached_share_width != share_width) {
                row.cached_share_width = std::move(share_width);
                row.share_fill->SetAttribute("style", Rml::String(row.cached_share_width));
            }

            std::string disclosure;
            if (node.has_required) {
                disclosure = std::format("{} {} / {} {}",
                                         LOC("ui.perf_required"), formatBytes(node.required_bytes),
                                         LOC("ui.perf_allocated"), formatBytes(node.measured_bytes));
            }
            setText(row.disclosure, row.cached_disclosure, std::move(disclosure));
            setText(row.allocated, row.cached_allocated, formatBytes(node.measured_bytes));

            const char* badge = closureGlyph(node.closure);
            const char* badge_title = "ui.perf_ledger_closes";
            if (node.closure == LedgerClosureState::Gap)
                badge_title = "ui.perf_ledger_gap";
            else if (node.closure == LedgerClosureState::Over)
                badge_title = "ui.perf_ledger_over";
            if (estimate) {
                badge = "EST";
                badge_title = "ui.perf_estimate_detected";
            } else if (degenerate) {
                badge = "=";
                badge_title = "ui.perf_degenerate_pair";
            } else if (node.has_required && node.measured_bytes > node.required_bytes) {
                badge_title = "ui.perf_slack";
            } else if (node.has_required && node.measured_bytes < node.required_bytes) {
                badge_title = "ui.perf_over_budget";
            } else if (node.state == AttributionState::Nested) {
                badge = kInheritIcon;
                badge_title = "ui.perf_nested_disclosure";
            } else if (node.state == AttributionState::Unjustified) {
                badge = kFlagIcon;
                badge_title = "ui.perf_no_owner";
            }
            setRawRml(row.badge, row.cached_badge, std::string(badge));
            row.badge->SetAttribute("title", Rml::String(LOC(badge_title)));
        }
    }

    void VramHudOverlay::applyCounters() {
        if (!counters_root_)
            return;

        struct Entry {
            std::string label;
            std::string value;
        };
        std::vector<Entry> entries;
        entries.reserve(state_.snapshot.iter_counters.size() + state_.snapshot.gauges.size() + 20);

        for (const auto& c : state_.snapshot.iter_counters) {
            if (c.value == 0)
                continue;
            entries.push_back({c.key + " (iter)", std::to_string(c.value)});
        }
        for (const auto& g : state_.snapshot.gauges) {
            const double v = g.value;
            std::string vs;
            if (std::abs(v) >= 1000.0 || v == std::floor(v)) {
                vs = std::format("{:.0f}", v);
            } else {
                vs = std::format("{:.3f}", v);
            }
            entries.push_back({g.key, std::move(vs)});
        }

        if (counters_empty_)
            counters_empty_->SetClass("hidden", !entries.empty());

        std::unordered_set<std::string> seen;
        seen.reserve(entries.size());
        Rml::Element* cursor = counters_root_->GetFirstChild();
        if (cursor == counters_empty_)
            cursor = cursor ? cursor->GetNextSibling() : nullptr;
        for (const auto& e : entries) {
            seen.insert(e.label);
            auto [it, inserted] = counter_rows_by_key_.try_emplace(e.label);
            auto& row = it->second;
            if (inserted) {
                auto row_ptr = document_->CreateElement("div");
                row_ptr->SetAttribute("class", "vram-hud-counter-row");
                Rml::Element* anchor = cursor;
                row.row = anchor ? counters_root_->InsertBefore(std::move(row_ptr), anchor)
                                 : counters_root_->AppendChild(std::move(row_ptr));
                auto* label = createSpan(document_, row.row, "vram-hud-counter-label");
                label->SetInnerRML(Rml::String(e.label));
                row.value = createSpan(document_, row.row, "vram-hud-counter-value");
            } else if (row.row != cursor) {
                auto owned = counters_root_->RemoveChild(row.row);
                row.row = cursor ? counters_root_->InsertBefore(std::move(owned), cursor)
                                 : counters_root_->AppendChild(std::move(owned));
            }
            cursor = row.row->GetNextSibling();
            setText(row.value, row.cached_value, std::string(e.value));
            row.row->SetClass("hidden", false);
        }

        for (auto it = counter_rows_by_key_.begin(); it != counter_rows_by_key_.end();) {
            if (!seen.contains(it->first)) {
                counters_root_->RemoveChild(it->second.row);
                it = counter_rows_by_key_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void VramHudOverlay::applyAnnotations() {
        if (!document_ || !anno_rows_root_)
            return;

        const auto clear_rows = [this]() {
            while (!anno_rows_.empty()) {
                if (anno_rows_.back().row)
                    anno_rows_root_->RemoveChild(anno_rows_.back().row);
                anno_rows_.pop_back();
            }
        };

        if (active_tab_ != "annotations") {
            clear_rows();
            return;
        }

        struct Entry {
            std::string category;
            std::string name;
            std::size_t live_bytes = 0;
            std::size_t peak_bytes = 0;
            double total_ms = 0.0;
            double last_ms = 0.0;
            double gpu_total_ms = 0.0;
            std::uint64_t calls = 0;
        };

        std::vector<Entry> entries;
        entries.reserve(state_.snapshot.rows.size() + state_.snapshot.tree.size() +
                        state_.snapshot.gauges.size() + state_.snapshot.iter_counters.size());

        // Labeled allocator metric rows -> tensor entries.
        for (const auto& r : state_.snapshot.rows) {
            if (r.label.empty())
                continue;
            const bool method_only = r.label == "slab" || r.label == "bucketed" ||
                                     r.label == "async" || r.label == "direct" ||
                                     r.label == "external" || r.label == "arena" ||
                                     r.label == "unknown";
            if (method_only)
                continue;
            Entry e;
            e.category = "T";
            e.name = r.label;
            e.live_bytes = r.live_bytes;
            e.peak_bytes = r.peak_bytes;
            entries.push_back(std::move(e));
        }

        // Leaf timer scopes -> kernel/function entries.
        for (const auto& n : state_.snapshot.tree) {
            if (n.timer_call_count == 0 || n.has_children)
                continue;
            Entry e;
            const bool is_kernel = n.path.find("kernel.") != std::string::npos ||
                                   n.path.find("shaders.") != std::string::npos;
            e.category = is_kernel ? "K" : "F";
            e.name = n.path;
            e.live_bytes = n.live_bytes;
            e.peak_bytes = n.peak_bytes;
            e.total_ms = n.total_ms;
            e.last_ms = n.last_ms;
            e.gpu_total_ms = n.gpu_total_ms;
            e.calls = n.timer_call_count;
            entries.push_back(std::move(e));
        }

        // Gauges -> "G" entries.
        for (const auto& g : state_.snapshot.gauges) {
            Entry e;
            e.category = "G";
            e.name = g.key;
            entries.push_back(std::move(e));
        }

        // Iteration counters -> "C" entries (skip zeros for noise reduction).
        for (const auto& c : state_.snapshot.iter_counters) {
            if (c.value == 0)
                continue;
            Entry e;
            e.category = "C";
            e.name = c.key;
            e.calls = c.value;
            entries.push_back(std::move(e));
        }

        // Filter.
        if (!anno_filter_text_lower_.empty()) {
            entries.erase(
                std::remove_if(entries.begin(), entries.end(),
                               [this](const Entry& e) {
                                   return toLowerAscii(e.name).find(anno_filter_text_lower_) ==
                                          std::string::npos;
                               }),
                entries.end());
        }

        // Stable alphabetical sort — values fluctuate every frame, so byte-sort would
        // shuffle rows on every snapshot. Use the Allocations tab when you want
        // largest-first; Annotations stays stable for searching.
        std::sort(entries.begin(), entries.end(),
                  [](const Entry& a, const Entry& b) { return a.name < b.name; });

        const auto total_entries = entries.size();
        if (entries.size() > kMaxAnnotationRows)
            entries.resize(kMaxAnnotationRows);

        if (anno_summary_value_) {
            std::string text = total_entries > entries.size()
                                   ? std::format("{} / {}", lfs::core::format_count(entries.size()), lfs::core::format_count(total_entries))
                                   : lfs::core::format_count(entries.size());
            setText(anno_summary_value_, cached_anno_summary_, std::move(text));
        }

        while (anno_rows_.size() > entries.size()) {
            anno_rows_root_->RemoveChild(anno_rows_.back().row);
            anno_rows_.pop_back();
        }
        while (anno_rows_.size() < entries.size()) {
            auto row_ptr = document_->CreateElement("div");
            row_ptr->SetAttribute("class", "vram-hud-anno-row");
            auto* row = anno_rows_root_->AppendChild(std::move(row_ptr));
            AnnotationRowElements e{};
            e.row = row;
            e.cat = createSpan(document_, row, "vram-hud-anno-cat");
            e.name = createSpan(document_, row, "vram-hud-anno-name");
            e.bytes = createSpan(document_, row, "vram-hud-anno-bytes");
            e.peak = createSpan(document_, row, "vram-hud-anno-peak");
            e.wall = createSpan(document_, row, "vram-hud-anno-wall");
            e.gpu = createSpan(document_, row, "vram-hud-anno-gpu");
            e.calls = createSpan(document_, row, "vram-hud-anno-calls");
            anno_rows_.push_back(std::move(e));
        }

        for (std::size_t i = 0; i < entries.size(); ++i) {
            auto& row = anno_rows_[i];
            setText(row.cat, row.cached_cat, std::string(entries[i].category));
            setText(row.name, row.cached_name, std::string(entries[i].name));
            setText(row.bytes, row.cached_bytes,
                    entries[i].live_bytes > 0 ? formatBytes(entries[i].live_bytes) : std::string("--"));
            setText(row.peak, row.cached_peak,
                    entries[i].peak_bytes > 0 ? formatBytes(entries[i].peak_bytes) : std::string("--"));
            setText(row.wall, row.cached_wall,
                    entries[i].calls > 0 || entries[i].total_ms > 0.0
                        ? formatTime(entries[i].last_ms > 0.0 ? entries[i].last_ms : entries[i].total_ms)
                        : std::string("--"));
            setText(row.gpu, row.cached_gpu,
                    entries[i].gpu_total_ms > 0.0 ? formatTime(entries[i].gpu_total_ms)
                                                  : std::string("--"));
            setText(row.calls, row.cached_calls,
                    entries[i].calls > 0 ? std::to_string(entries[i].calls) : std::string("--"));
        }
    }

    void VramHudOverlay::applyAllocations() {
        if (!allocs_rows_root_)
            return;

        struct Entry {
            std::string scope;
            std::string label;
            std::size_t live_bytes;
        };
        std::vector<Entry> entries;
        entries.reserve(state_.snapshot.rows.size());
        for (const auto& r : state_.snapshot.rows) {
            if (r.live_bytes == 0)
                continue;
            entries.push_back({r.scope, r.label, r.live_bytes});
        }
        std::sort(entries.begin(), entries.end(),
                  [](const Entry& a, const Entry& b) { return a.live_bytes > b.live_bytes; });

        std::size_t total_live = 0;
        for (const auto& e : entries)
            total_live += e.live_bytes;
        const std::size_t denom = bestProcessUsed(state_.snapshot) > 0
                                      ? bestProcessUsed(state_.snapshot)
                                      : total_live;

        if (allocs_summary_value_) {
            std::string text = std::format("{} · {}", lfs::core::format_count(entries.size()), formatBytes(total_live));
            setText(allocs_summary_value_, cached_allocs_summary_, std::move(text));
        }

        while (allocs_rows_.size() > entries.size()) {
            allocs_rows_root_->RemoveChild(allocs_rows_.back().row);
            allocs_rows_.pop_back();
        }
        while (allocs_rows_.size() < entries.size()) {
            auto row_ptr = document_->CreateElement("div");
            row_ptr->SetAttribute("class", "vram-hud-allocs-row");
            auto* row = allocs_rows_root_->AppendChild(std::move(row_ptr));
            AllocRowElements e{};
            e.row = row;
            e.name = createSpan(document_, row, "vram-hud-allocs-name");
            e.bytes = createSpan(document_, row, "vram-hud-allocs-bytes");
            e.pct = createSpan(document_, row, "vram-hud-allocs-pct");
            allocs_rows_.push_back(std::move(e));
        }

        for (std::size_t i = 0; i < entries.size(); ++i) {
            auto& row = allocs_rows_[i];
            std::string name = entries[i].label.empty()
                                   ? entries[i].scope
                                   : entries[i].scope + " \xC2\xB7 " + entries[i].label;
            setText(row.name, row.cached_name, std::move(name));
            setText(row.bytes, row.cached_bytes, formatBytes(entries[i].live_bytes));
            setText(row.pct, row.cached_pct, formatPercent(entries[i].live_bytes, denom));
        }
    }

    void VramHudOverlay::primeDefaultCollapse() {
        for (const auto& node : state_.snapshot.tree) {
            if (node.has_children && node.depth >= kDefaultCollapseDepth)
                collapsed_paths_.insert(node.path);
        }
    }

    void VramHudOverlay::primeDefaultLedgerCollapse(
        const lfs::diagnostics::VramLedgerTree& ledger) {
        const auto visit = [&](auto&& self,
                               const lfs::diagnostics::VramLedgerNode& node,
                               const std::string& path,
                               const std::size_t depth) -> void {
            if (!node.children.empty() && depth >= kDefaultCollapseDepth)
                collapsed_paths_.insert(path);
            for (const auto& child : node.children)
                self(self, child, path + "/" + child.name, depth + 1);
        };
        for (const auto& root : ledger.roots) {
            const auto path = std::format("ledger/{}/{}",
                                          static_cast<unsigned>(root.root_id), root.name);
            visit(visit, root, path, 0);
        }
        schedulePersistSave();
    }

    void VramHudOverlay::applyTree(std::size_t process_used) {
        if (!rows_root_)
            return;

        const auto& tree = state_.snapshot.tree;
        visible_paths_.clear();
        visible_paths_.reserve(tree.size());
        snapshot_paths_.reserve(snapshot_paths_.size() + tree.size());
        filter_ancestors_.clear();

        const bool filter_active = !filter_text_lower_.empty();
        if (filter_active) {
            for (const auto& node : tree) {
                if (toLowerAscii(node.name).find(filter_text_lower_) != std::string::npos ||
                    toLowerAscii(node.path).find(filter_text_lower_) != std::string::npos) {
                    std::string_view path = node.path;
                    while (true) {
                        const auto slash = path.find_last_of('/');
                        if (slash == std::string_view::npos)
                            break;
                        path.remove_suffix(path.size() - slash);
                        filter_ancestors_.emplace(path);
                    }
                }
            }
        }

        struct VisibleEntry {
            const lfs::diagnostics::VramTreeNodeSnapshot* node;
            bool collapsed_self;
        };
        std::vector<VisibleEntry> visible_nodes;
        visible_nodes.reserve(tree.size());

        std::vector<bool> collapsed_at_depth;
        collapsed_at_depth.reserve(8);

        for (const auto& node : tree) {
            snapshot_paths_.insert(node.path);

            while (collapsed_at_depth.size() > node.depth)
                collapsed_at_depth.pop_back();

            const bool hidden_by_parent =
                std::any_of(collapsed_at_depth.begin(), collapsed_at_depth.end(),
                            [](bool b) { return b; });

            const bool collapsed_self =
                node.has_children && !filter_active && collapsed_paths_.contains(node.path);

            bool filter_pass = true;
            if (filter_active) {
                const bool self_match =
                    toLowerAscii(node.name).find(filter_text_lower_) != std::string::npos ||
                    toLowerAscii(node.path).find(filter_text_lower_) != std::string::npos;
                const bool is_ancestor = filter_ancestors_.contains(node.path);
                filter_pass = self_match || is_ancestor;
            }

            if (!hidden_by_parent && filter_pass) {
                visible_paths_.insert(node.path);
                visible_nodes.push_back({&node, collapsed_self});
            }

            if (node.has_children)
                collapsed_at_depth.push_back(collapsed_self || hidden_by_parent);
        }

        // Drop rows whose path won't be visible this frame (vanished from snapshot OR hidden by parent).
        for (auto it = rows_by_path_.begin(); it != rows_by_path_.end();) {
            if (!visible_paths_.contains(it->first)) {
                rows_root_->RemoveChild(it->second.row);
                it = rows_by_path_.erase(it);
            } else {
                ++it;
            }
        }

        Rml::Element* cursor = rows_root_->GetFirstChild();
        for (const auto& vn : visible_nodes) {
            const auto& node = *vn.node;
            const bool collapsed_self = vn.collapsed_self;

            auto [it, inserted] = rows_by_path_.try_emplace(node.path);
            auto& row = it->second;
            if (inserted) {
                auto row_ptr = document_->CreateElement("div");
                Rml::Element* anchor = cursor ? cursor : empty_row_;
                row.row = rows_root_->InsertBefore(std::move(row_ptr), anchor);
                row.name_cell = createSpan(document_, row.row, "vram-hud-row-name");
                row.toggle = createSpan(document_, row.name_cell, "expand-toggle vram-hud-expand-toggle");
                row.label = createSpan(document_, row.name_cell, "vram-hud-node-label");
                row.badges = createSpan(document_, row.name_cell, "vram-hud-row-badges");
                row.live = createSpan(document_, row.row, "vram-hud-col-live");
                row.peak = createSpan(document_, row.row, "vram-hud-col-peak");
                row.delta = createSpan(document_, row.row, "vram-hud-col-delta");
                row.time = createSpan(document_, row.row, "vram-hud-col-time");
                row.gpu = createSpan(document_, row.row, "vram-hud-col-gpu");
            } else if (row.row != cursor) {
                auto owned = rows_root_->RemoveChild(row.row);
                Rml::Element* anchor = cursor ? cursor : empty_row_;
                row.row = rows_root_->InsertBefore(std::move(owned), anchor);
            }
            cursor = row.row->GetNextSibling();

            std::string classes = "vram-hud-tree-row";
            if (node.has_children)
                classes += " has-children";
            if (collapsed_self)
                classes += " is-collapsed";
            if (node.timer_scope)
                classes += " scope-timer";
            if (node.vram_delta_scope)
                classes += " scope-delta";
            applyRowClasses(row.row, row.cached_classes, std::move(classes));

            if (node.has_children) {
                row.row->SetAttribute("data-vram-node", Rml::String(node.path));
                row.toggle->SetAttribute("data-vram-node", Rml::String(node.path));
            } else if (row.cached_has_children) {
                row.row->RemoveAttribute("data-vram-node");
                row.toggle->RemoveAttribute("data-vram-node");
            }
            row.cached_has_children = node.has_children;

            std::string padding = std::format("padding-left: {}dp;", node.depth * kRowIndentPx);
            if (row.cached_padding != padding) {
                row.name_cell->SetAttribute("style", Rml::String(padding));
                row.cached_padding = std::move(padding);
            }

            const char* toggle_glyph = node.has_children
                                           ? (collapsed_self ? "\xE2\x96\xB6" : "\xE2\x96\xBC")
                                           : " ";
            if (row.toggle && row.cached_toggle != toggle_glyph) {
                row.cached_toggle = toggle_glyph;
                row.toggle->SetInnerRML(Rml::String(toggle_glyph));
            }

            setText(row.label, row.cached_name, std::string(node.name));

            std::string badges;
            if (node.timer_scope)
                badges += "T";
            if (node.vram_delta_scope)
                badges += "D";
            if (node.has_metrics)
                badges += "M";
            if (row.cached_badges != badges) {
                row.cached_badges = badges;
                if (badges.empty()) {
                    row.badges->SetInnerRML("");
                } else {
                    std::string badge_rml = "<em>";
                    escapeRmlInto(badge_rml, badges);
                    badge_rml += "</em>";
                    row.badges->SetInnerRML(Rml::String(badge_rml));
                }
            }

            std::string live_text = formatBytes(node.live_bytes);
            const auto live_pct = formatPercent(node.live_bytes, process_used);
            std::string live_rml;
            live_rml.reserve(live_text.size() + live_pct.size() + 16);
            live_rml += live_text;
            if (!live_pct.empty()) {
                live_rml += "<em>";
                live_rml += live_pct;
                live_rml += "</em>";
            }
            setRawRml(row.live, row.cached_live, std::move(live_rml));

            setText(row.peak, row.cached_peak, formatBytes(node.peak_bytes));

            std::string delta_rml;
            if (node.vram_delta_count > 0) {
                delta_rml = formatSignedBytes(node.last_vram_delta_bytes);
                if (node.vram_delta_count > 1) {
                    delta_rml += "<em>";
                    delta_rml += formatSignedBytes(node.net_vram_delta_bytes);
                    delta_rml += "</em>";
                }
            } else {
                delta_rml = "--";
            }
            setRawRml(row.delta, row.cached_delta, std::move(delta_rml));

            std::string time_rml;
            if (node.timer_call_count > 0) {
                time_rml = formatTime(node.last_ms > 0.0 ? node.last_ms : node.total_ms);
                if (node.timer_call_count > 1) {
                    time_rml += "<em>x";
                    time_rml += std::to_string(node.timer_call_count);
                    time_rml += "</em>";
                }
            } else {
                time_rml = "--";
            }
            setRawRml(row.time, row.cached_time, std::move(time_rml));

            std::string gpu_rml;
            if (node.gpu_call_count > 0) {
                gpu_rml = formatTime(node.gpu_last_ms > 0.0 ? node.gpu_last_ms : node.gpu_total_ms);
                if (node.gpu_call_count > 1) {
                    gpu_rml += "<em>x";
                    gpu_rml += std::to_string(node.gpu_call_count);
                    gpu_rml += "</em>";
                }
            } else {
                gpu_rml = "--";
            }
            setRawRml(row.gpu, row.cached_gpu, std::move(gpu_rml));

            row.row->SetClass("hidden", false);
        }

        if (empty_row_)
            empty_row_->SetClass("hidden", !visible_paths_.empty());

        pruneCollapsedSet();
    }

    void VramHudOverlay::pruneCollapsedSet() {
        const bool changed_before = persistence_dirty_;
        for (auto it = collapsed_paths_.begin(); it != collapsed_paths_.end();) {
            const bool inactive_ledger_path = it->rfind("ledger/", 0) == 0 &&
                                              active_tab_ != "ledger";
            if (!inactive_ledger_path && !snapshot_paths_.contains(*it)) {
                it = collapsed_paths_.erase(it);
                persistence_dirty_ = true;
            } else {
                ++it;
            }
        }
        if (!changed_before && persistence_dirty_) {
            // pruned entries no longer match live tree — persist on next dragend or shutdown.
        }
    }

    void VramHudOverlay::toggleNode(const std::string& path) {
        if (collapsed_paths_.contains(path))
            collapsed_paths_.erase(path);
        else
            collapsed_paths_.insert(path);
        schedulePersistSave();
        apply();
    }

    void VramHudOverlay::ClickListener::ProcessEvent(Rml::Event& event) {
        if (!owner)
            return;
        auto* target = event.GetTargetElement();
        if (event.GetId() == Rml::EventId::Mouseover ||
            event.GetId() == Rml::EventId::Mouseout) {
            int highlighted = -1;
            if (event.GetId() == Rml::EventId::Mouseover) {
                for (auto* el = target; el; el = el->GetParentNode()) {
                    const auto value = el->GetAttribute<Rml::String>("data-vram-owner", "");
                    if (!value.empty()) {
                        highlighted = std::atoi(value.c_str());
                        break;
                    }
                }
            }
            if (owner->timeline_element_)
                owner->timeline_element_->setHighlightedOwner(highlighted);
            return;
        }
        const bool is_dblclick = event.GetId() == Rml::EventId::Dblclick;

        // Double-click expanded card header → collapse to strip.
        if (is_dblclick) {
            while (target) {
                if (target->GetId() == "vram-hud-header" || target->GetId() == "perf-hud-card") {
                    if (owner->state_.perf_hud.visible && owner->state_.perf_hud.expanded) {
                        lfs::core::events::ui::TogglePerfHudExpanded{}.emit();
                        event.StopPropagation();
                    }
                    return;
                }
                target = target->GetParentNode();
            }
            return;
        }

        target = event.GetTargetElement();
        while (target) {
            const auto window = target->GetAttribute<Rml::String>("data-vram-window", "");
            if (!window.empty()) {
                owner->window_seconds_ = std::atoi(window.c_str());
                owner->last_timeline_rendered_ms_ = 0;
                owner->schedulePersistSave();
                owner->persistNow();
                owner->applyTimeline();
                event.StopPropagation();
                return;
            }
            if (!target->GetAttribute<Rml::String>("data-vram-axis", "").empty()) {
                owner->iteration_axis_ = !owner->iteration_axis_;
                owner->last_timeline_rendered_ms_ = 0;
                owner->schedulePersistSave();
                owner->persistNow();
                owner->applyTimeline();
                event.StopPropagation();
                return;
            }
            if (!target->GetAttribute<Rml::String>("data-vram-scale", "").empty()) {
                owner->device_scale_ = !owner->device_scale_;
                owner->last_timeline_rendered_ms_ = 0;
                owner->schedulePersistSave();
                owner->persistNow();
                owner->applyTimeline();
                event.StopPropagation();
                return;
            }
            if (!target->GetAttribute<Rml::String>("data-vram-baseline", "").empty()) {
                owner->baseline_rows_.clear();
                const auto breakdown = lfs::diagnostics::buildVramOwnerBreakdown(
                    owner->state_.snapshot, owner->state_.snapshot.process.shared_scratch_bytes > 0);
                for (const auto& row : breakdown.rows)
                    owner->baseline_rows_[row.scope + "\x1f" + row.label] = row.bytes;
                owner->baseline_bytes_ = breakdown.bytes;
                owner->last_timeline_rendered_ms_ = 0;
                owner->applyTimeline();
                event.StopPropagation();
                return;
            }
            if (!target->GetAttribute<Rml::String>("data-vram-export", "").empty()) {
                owner->exportTimeline();
                event.StopPropagation();
                return;
            }
            if (!target->GetAttribute<Rml::String>("data-vram-opacity", "").empty()) {
                owner->opacity_ = owner->opacity_ <= 0.45f ? 1.0f : owner->opacity_ - 0.1f;
                owner->schedulePersistSave();
                owner->persistNow();
                owner->apply();
                event.StopPropagation();
                return;
            }
            const auto section = target->GetAttribute<Rml::String>("data-vram-section", "");
            if (!section.empty()) {
                if (section == "peak")
                    owner->peak_collapsed_ = !owner->peak_collapsed_;
                if (section == "movers")
                    owner->movers_collapsed_ = !owner->movers_collapsed_;
                owner->last_timeline_rendered_ms_ = 0;
                owner->schedulePersistSave();
                owner->persistNow();
                owner->applyTimeline();
                event.StopPropagation();
                return;
            }
            const auto category = target->GetAttribute<Rml::String>("data-vram-owner", "");
            if (!category.empty()) {
                const auto owner_id = std::atoi(category.c_str());
                if (owner_id >= 0 && owner_id < static_cast<int>(lfs::diagnostics::kVramOwnerCount)) {
                    if (target->IsClassSet("vram-hud-mover-row")) {
                        owner->timeline_element_->setHighlightedOwner(owner_id);
                        event.StopPropagation();
                        return;
                    }
                    owner->visible_categories_ ^= static_cast<std::uint16_t>(1u << owner_id);
                    owner->last_timeline_rendered_ms_ = 0;
                    owner->schedulePersistSave();
                    owner->persistNow();
                    owner->applyTimeline();
                }
                event.StopPropagation();
                return;
            }
            const auto toggle_expanded = target->GetAttribute<Rml::String>("data-perf-toggle-expanded", "");
            if (!toggle_expanded.empty()) {
                // The release that ends a header drag is not a click.
                if (owner->header_drag_moved_) {
                    owner->header_drag_moved_ = false;
                    event.StopPropagation();
                    return;
                }
                lfs::core::events::ui::TogglePerfHudExpanded{}.emit();
                event.StopPropagation();
                return;
            }
            const auto perf_tab = target->GetAttribute<Rml::String>("data-perf-tab", "");
            if (!perf_tab.empty()) {
                lfs::core::events::ui::OpenPerfHudLedger{}.emit();
                owner->setActiveTab("ledger");
                event.StopPropagation();
                return;
            }
            const auto enable_tracking =
                target->GetAttribute<Rml::String>("data-perf-enable-tracking", "");
            if (!enable_tracking.empty()) {
                owner->enableDetailedTracking();
                event.StopPropagation();
                return;
            }
            const auto key = target->GetAttribute<Rml::String>("data-vram-node", "");
            if (!key.empty()) {
                owner->toggleNode(std::string(key));
                event.StopPropagation();
                return;
            }
            target = target->GetParentNode();
        }
    }

    void VramHudOverlay::enableDetailedTracking() {
        lfs::diagnostics::VramProfiler::instance().setEnabled(true);
    }

    void VramHudOverlay::exportTimeline() {
        const auto now = std::chrono::system_clock::now().time_since_epoch();
        const auto stamp = std::chrono::duration_cast<std::chrono::seconds>(now).count();
        std::filesystem::path directory;
        if (auto* manager = lfs::vis::services().trainerOrNull()) {
            if (auto* trainer = manager->getTrainer())
                directory = trainer->get_output_path();
        }
        if (directory.empty()) {
            const auto paths = lfs::core::UserPaths::resolve();
            if (!paths)
                return;
            directory = paths->dataDir() / "vram";
        }
        std::error_code ec;
        lfs::core::native_fs::create_directories(directory, ec);
        if (ec)
            return;
        const auto path = directory / std::format("vram_timeline_{}.csv", stamp);
        auto temp = path;
        temp += ".tmp";
        {
            std::ofstream file(lfs::core::native_fs::native_path(temp), std::ios::binary);
            if (!file)
                return;
            file << timeline_.csv();
            if (!file)
                return;
        }
        lfs::core::native_fs::rename(temp, path, ec);
        if (!ec && export_path_) {
            std::string escaped;
            escapeRmlInto(escaped, lfs::core::path_to_utf8(path));
            export_path_->SetInnerRML(std::format("{} {}", LOC("ui.vram_exported_to"), escaped));
        }
    }

    void VramHudOverlay::TimelineListener::ProcessEvent(Rml::Event& event) {
        if (!owner)
            return;
        if (event.GetTargetElement() == owner->mover_filter_) {
            if (auto* input = dynamic_cast<Rml::ElementFormControlInput*>(owner->mover_filter_)) {
                owner->mover_filter_text_ = input->GetValue();
                owner->last_timeline_rendered_ms_ = 0;
                owner->applyTimeline();
            }
            return;
        }
        if (!owner->timeline_element_)
            return;
        if (event.GetId() == Rml::EventId::Dblclick) {
            owner->window_seconds_ = 0;
            owner->last_timeline_rendered_ms_ = 0;
            owner->schedulePersistSave();
            owner->persistNow();
            owner->applyTimeline();
            return;
        }
        const auto x = event.GetParameter("mouse_x", 0.f) -
                       owner->timeline_element_->GetAbsoluteOffset().x;
        if (event.GetId() == Rml::EventId::Dragstart) {
            owner->timeline_drag_start_x_ = x;
            return;
        }
        if (event.GetId() == Rml::EventId::Dragend) {
            if (owner->timeline_drag_start_x_ >= 0.f) {
                const auto width = owner->timeline_element_->GetBox().GetSize().x;
                const auto span = owner->window_seconds_ > 0 ? owner->window_seconds_ : static_cast<int>(owner->timeline_.points().size());
                owner->window_seconds_ = std::max(1, static_cast<int>(
                                                         std::abs(x - owner->timeline_drag_start_x_) / std::max(1.f, width) * span));
                owner->timeline_drag_start_x_ = -1.f;
                owner->last_timeline_rendered_ms_ = 0;
                owner->schedulePersistSave();
                owner->persistNow();
                owner->applyTimeline();
            }
            return;
        }
        if (event.GetId() != Rml::EventId::Mousemove || !owner->timeline_tooltip_)
            return;
        const auto points = owner->timeline_.points();
        if (points.empty())
            return;
        const auto width = owner->timeline_element_->GetBox().GetSize().x;
        const auto fraction = std::clamp(x / std::max(1.f, width), 0.f, 1.f);
        if (owner->timeline_crosshair_) {
            owner->timeline_crosshair_->SetClass("active", true);
            owner->timeline_crosshair_->SetProperty("left", std::format("{:.1f}%", 100.f * fraction));
        }
        const auto end = points.back().epoch_ms;
        const auto begin = owner->window_seconds_ > 0
                               ? end - static_cast<std::int64_t>(owner->window_seconds_) * 1000
                               : points.front().epoch_ms;
        const auto selected = begin + static_cast<std::int64_t>((end - begin) * fraction);
        auto it = std::lower_bound(points.begin(), points.end(), selected,
                                   [](const auto& p, std::int64_t t) { return p.epoch_ms < t; });
        if (it == points.end())
            --it;
        const auto previous = it == points.begin() ? it : it - 1;
        const auto elapsed = std::max<std::int64_t>(0, (it->epoch_ms - points.front().epoch_ms) / 1000);
        std::string info = std::format("{}:{:02} · {} {} · {} {} · {} {}",
                                       elapsed / 60, elapsed % 60, LOC("ui.vram_hover_iteration"),
                                       it->iteration, it->splats, LOC("ui.vram_hover_splats"),
                                       LOC("ui.vram_hover_process"), formatBytes(it->process_bytes));
        std::array<std::size_t, lfs::diagnostics::kVramOwnerCount> order{};
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return it->bytes[a] > it->bytes[b];
        });
        for (const auto i : order) {
            info += std::format("<br/>{}: {} · Δ {} · {} {}",
                                lfs::event::LocalizationManager::getInstance().get(kOwnerKeys[i]),
                                it->bytes[i] >= 0
                                    ? formatBytes(static_cast<std::size_t>(it->bytes[i]))
                                    : formatSignedBytes(it->bytes[i]),
                                formatSignedBytes(it->bytes[i] - previous->bytes[i]),
                                LOC("ui.vram_hover_base"),
                                formatSignedBytes(it->bytes[i] - owner->baseline_bytes_[i]));
        }
        info += std::format("<br/>{} {} / {}", LOC("ui.vram_hover_device"), formatBytes(it->device_bytes),
                            formatBytes(it->capacity_bytes));
        const auto marker_window = std::max<std::int64_t>(1000, static_cast<std::int64_t>(
                                                                    (end - begin) * 36 /
                                                                    std::max(1.f, width)));
        for (const auto& marker : owner->timeline_.markers()) {
            if (std::llabs(marker.epoch_ms - selected) <= marker_window) {
                std::string event_text;
                escapeRmlInto(event_text, marker.kind + ": " + marker.text);
                info += "<br/>" + event_text;
            }
        }
        owner->timeline_tooltip_->SetInnerRML(info);
    }

    void VramHudOverlay::HeaderDragListener::ProcessEvent(Rml::Event& event) {
        if (owner)
            owner->onHeaderDrag(event);
    }

    void VramHudOverlay::ResizeDragListener::ProcessEvent(Rml::Event& event) {
        if (owner)
            owner->onResizeDrag(event);
    }

    void VramHudOverlay::FilterListener::ProcessEvent(Rml::Event& event) {
        if (owner)
            owner->onFilterChange(event);
    }

    void VramHudOverlay::onHeaderDrag(Rml::Event& event) {
        if (!root_)
            return;
        const auto type = event.GetId();
        const float mx = event.GetParameter("mouse_x", 0.0f);
        const float my = event.GetParameter("mouse_y", 0.0f);
        if (type == Rml::EventId::Mousedown) {
            header_drag_moved_ = false;
            return;
        }
        if (type == Rml::EventId::Dragstart) {
            const bool compact = state_.perf_hud.visible && !state_.perf_hud.expanded;
            auto* const drag_surface = compact && perf_strip_ ? perf_strip_ : root_;
            const auto drag_offset = drag_surface->GetAbsoluteOffset(Rml::BoxArea::Border);
            const auto drag_size = drag_surface->GetBox().GetSize(Rml::BoxArea::Border);
            if (!vram_hud_geometry::capturesPointer(
                    true, drag_offset.x, drag_offset.y, drag_size.x, drag_size.y, mx, my))
                return;
            snap_corner_ = 0;
            dragging_header_ = true;
            pointer_captured_ = true;
            const auto box = root_->GetAbsoluteOffset(Rml::BoxArea::Border);
            const auto origin = viewportOrigin(
                root_, viewport_origin_, has_viewport_geometry_);
            drag_start_pos_x_ = vram_hud_geometry::toLocal(box.x, origin.x);
            drag_start_pos_y_ = vram_hud_geometry::toLocal(box.y, origin.y);
            drag_start_mouse_x_ = mx;
            drag_start_mouse_y_ = my;
            event.StopPropagation();
        } else if (type == Rml::EventId::Drag && dragging_header_) {
            const float dx = mx - drag_start_mouse_x_;
            const float dy = my - drag_start_mouse_y_;
            if (vram_hud_geometry::movedPastClickSlop(dx, dy))
                header_drag_moved_ = true;
            const auto bounds = viewportSize(
                root_, document_, viewport_size_, has_viewport_geometry_);
            const auto extent = displayExtent();
            pos_x_ = std::max(
                0.0f, vram_hud_geometry::clampDragPosition(
                          drag_start_pos_x_ + dx, extent.x, bounds.x));
            pos_y_ = std::max(
                0.0f, vram_hud_geometry::clampDragPosition(
                          drag_start_pos_y_ + dy, extent.y, bounds.y));
            root_->SetProperty("right", "auto");
            root_->SetProperty("left", std::format("{:.1f}px", pos_x_));
            root_->SetProperty("top", std::format("{:.1f}px", pos_y_));
            event.StopPropagation();
        } else if (type == Rml::EventId::Dragend && dragging_header_) {
            dragging_header_ = false;
            pointer_captured_ = dragging_resize_;
            const auto bounds = viewportSize(
                root_, document_, viewport_size_, has_viewport_geometry_);
            const auto extent = displayExtent();
            const auto left = pos_x_ < 24.0f;
            const auto right = bounds.x - pos_x_ - extent.x < 24.0f;
            const auto top = pos_y_ < 24.0f;
            const auto bottom = bounds.y - pos_y_ - extent.y < 24.0f;
            if ((left || right) && (top || bottom)) {
                pos_x_ = left ? 0.f : std::max(0.f, bounds.x - extent.x);
                pos_y_ = top ? 0.f : std::max(0.f, bounds.y - extent.y);
                snap_corner_ = top ? (left ? 1 : 2) : (left ? 3 : 4);
                root_->SetProperty("left", std::format("{:.1f}px", pos_x_));
                root_->SetProperty("top", std::format("{:.1f}px", pos_y_));
            } else {
                snap_corner_ = 0;
            }
            schedulePersistSave();
            persistNow();
            event.StopPropagation();
        }
    }

    void VramHudOverlay::onResizeDrag(Rml::Event& event) {
        if (!root_)
            return;
        const auto type = event.GetId();
        const float mx = event.GetParameter("mouse_x", 0.0f);
        const float my = event.GetParameter("mouse_y", 0.0f);
        if (type == Rml::EventId::Dragstart) {
            const auto position = root_->GetAbsoluteOffset(Rml::BoxArea::Border) -
                                  viewportOrigin(root_, viewport_origin_, has_viewport_geometry_);
            const auto box = root_->GetBox().GetSize(Rml::BoxArea::Border);
            // Keep the corner as persistent intent, but pin the displayed
            // origin for this drag so layout cannot repeatedly re-anchor it.
            drag_start_pos_x_ = position.x;
            drag_start_pos_y_ = position.y;
            if (snap_corner_ == 0) {
                pos_x_ = position.x;
                pos_y_ = position.y;
            }
            dragging_resize_ = true;
            pointer_captured_ = true;
            applyDisplayedGeometry();
            drag_start_size_w_ = box.x;
            drag_start_size_h_ = box.y;
            drag_start_mouse_x_ = mx;
            drag_start_mouse_y_ = my;
            event.StopPropagation();
        } else if (type == Rml::EventId::Drag && dragging_resize_) {
            const float dx = mx - drag_start_mouse_x_;
            const float dy = my - drag_start_mouse_y_;
            const auto bounds = viewportSize(
                root_, document_, viewport_size_, has_viewport_geometry_);
            size_w_ = vram_hud_geometry::clampExtent(
                drag_start_size_w_ + dx, kMinHudWidthPx, bounds.x, drag_start_pos_x_,
                (snap_corner_ == 2 || snap_corner_ == 4) ? 0.0f : vram_hud_geometry::kViewportPadding);
            size_h_ = vram_hud_geometry::clampExtent(
                drag_start_size_h_ + dy, kMinHudHeightPx, bounds.y, drag_start_pos_y_,
                (snap_corner_ == 3 || snap_corner_ == 4) ? 0.0f : vram_hud_geometry::kViewportPadding);
            root_->SetProperty("width", std::format("{:.1f}px", size_w_));
            root_->SetProperty("height", std::format("{:.1f}px", size_h_));
            event.StopPropagation();
        } else if (type == Rml::EventId::Dragend && dragging_resize_) {
            dragging_resize_ = false;
            pointer_captured_ = dragging_header_;
            applyDisplayedGeometry();
            schedulePersistSave();
            persistNow();
            event.StopPropagation();
        }
    }

    void VramHudOverlay::onFilterChange(Rml::Event& event) {
        if (!filter_input_)
            return;
        auto* input = dynamic_cast<Rml::ElementFormControlInput*>(filter_input_);
        if (!input)
            return;
        const std::string value = input->GetValue();
        if (value == filter_text_)
            return;
        filter_text_ = value;
        filter_text_lower_ = toLowerAscii(filter_text_);
        updateFilterClearVisibility();
        apply();
        event.StopPropagation();
    }

} // namespace lfs::vis::gui
