/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/rmlui/elements/loss_graph_element.hpp"

#include "gui/rmlui/rml_theme.hpp"
#include "theme/theme.hpp"

#include <RmlUi/Core/RenderManager.h>
#include <algorithm>
#include <cassert>
#include <cmath>

namespace lfs::vis::gui {

    LossGraphElement::LossGraphElement(const Rml::String& tag) : Rml::Element(tag) {}

    bool LossGraphElement::GetIntrinsicDimensions(Rml::Vector2f& dimensions, float& ratio) {
        dimensions = {1.f, 60.f};
        ratio = 0.f;
        return true;
    }

    void LossGraphElement::OnResize() { dirty_ = true; }

    void LossGraphElement::setData(const std::deque<float>& data) {
        data_ = data;
        if (data_.size() > MAX_POINTS)
            data_.erase(data_.begin(), data_.begin() + static_cast<long>(data_.size() - MAX_POINTS));

        if (data_.empty()) {
            data_min_ = 0.0f;
            data_max_ = 1.0f;
        } else {
            data_min_ = *std::min_element(data_.begin(), data_.end());
            data_max_ = *std::max_element(data_.begin(), data_.end());
            if (data_min_ == data_max_) {
                data_min_ -= 1.0f;
                data_max_ += 1.0f;
            } else {
                const float margin = (data_max_ - data_min_) * MARGIN_FACTOR;
                data_min_ -= margin;
                data_max_ += margin;
            }
        }
        dirty_ = true;
    }

    void LossGraphElement::rebuild() {
        auto* rm = GetRenderManager();
        if (!rm)
            return;

        const float w = GetBox().GetSize(Rml::BoxArea::Content).x;
        const float h = GetBox().GetSize(Rml::BoxArea::Content).y;
        if (w <= 0.f || h <= 0.f)
            return;

        const float graph_top = VERT_PAD;
        const float graph_bottom = h - VERT_PAD;
        const float graph_h = graph_bottom - graph_top;
        if (graph_h <= 0.f)
            return;

        const auto& pal = lfs::vis::theme().palette;
        const auto to_byte = [](float v) { return static_cast<Rml::byte>(std::clamp(v * 255.0f, 0.0f, 255.0f)); };
        {
            Rml::Mesh mesh;
            Rml::ColourbPremultiplied bg_col(to_byte(pal.background.x), to_byte(pal.background.y),
                                             to_byte(pal.background.z), 255);
            mesh.vertices.push_back({{0, 0}, bg_col, {0, 0}});
            mesh.vertices.push_back({{w, 0}, bg_col, {0, 0}});
            mesh.vertices.push_back({{w, h}, bg_col, {0, 0}});
            mesh.vertices.push_back({{0, h}, bg_col, {0, 0}});
            mesh.indices = {0, 1, 2, 0, 2, 3};
            bg_geom_ = rm->MakeGeometry(std::move(mesh));
        }

        {
            Rml::Mesh mesh;
            Rml::ColourbPremultiplied grid_col(to_byte(pal.border.x), to_byte(pal.border.y),
                                               to_byte(pal.border.z), 255);
            const float line_h = 1.0f;

            for (int i = 0; i < TICK_COUNT; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(TICK_COUNT - 1);
                const float y = graph_top + graph_h * (1.0f - t);
                const int base = static_cast<int>(mesh.vertices.size());
                mesh.vertices.push_back({{0, y}, grid_col, {0, 0}});
                mesh.vertices.push_back({{w, y}, grid_col, {0, 0}});
                mesh.vertices.push_back({{w, y + line_h}, grid_col, {0, 0}});
                mesh.vertices.push_back({{0, y + line_h}, grid_col, {0, 0}});
                mesh.indices.push_back(base);
                mesh.indices.push_back(base + 1);
                mesh.indices.push_back(base + 2);
                mesh.indices.push_back(base);
                mesh.indices.push_back(base + 2);
                mesh.indices.push_back(base + 3);
            }
            grid_geom_ = rm->MakeGeometry(std::move(mesh));
        }

        {
            Rml::Mesh mesh;
            const int count = static_cast<int>(data_.size());
            if (count == 0) {
                line_geom_ = rm->MakeGeometry(std::move(mesh));
                dirty_ = false;
                return;
            }

            const bool evaluation = GetId() == "psnr-graph-el";
            const auto& color = evaluation ? pal.success : pal.primary;
            const Rml::ColourbPremultiplied line_col(to_byte(color.x), to_byte(color.y), to_byte(color.z), 255);
            const int mean_window = std::clamp(GetAttribute<int>("mean-window", 1), 1, count);
            const auto raw_col = mean_window > 1
                                     ? Rml::ColourbPremultiplied(to_byte(pal.text.x * .55f), to_byte(pal.text.y * .55f),
                                                                 to_byte(pal.text.z * .55f), 140)
                                     : line_col;
            const float range = data_max_ - data_min_;
            assert(range > 0.0f);

            // Raw samples determine the scale, so a brief spike stays visible
            // even when the optional trailing mean changes very little.
            const auto point = [&](int i, float value) {
                const float x = count == 1 ? w * 0.5f : w * i / (count - 1);
                return Rml::Vector2f{x, graph_bottom - (value - data_min_) * graph_h / range};
            };
            const auto segment = [&](Rml::Vector2f a, Rml::Vector2f b, float width, Rml::ColourbPremultiplied color) {
                const auto d = b - a;
                const auto normal = Rml::Vector2f{-d.y, d.x} * (0.5f * width / std::max(0.001f, d.Magnitude()));
                const int base = static_cast<int>(mesh.vertices.size());
                mesh.vertices.push_back({a + normal, color, {}});
                mesh.vertices.push_back({a - normal, color, {}});
                mesh.vertices.push_back({b + normal, color, {}});
                mesh.vertices.push_back({b - normal, color, {}});
                mesh.indices.insert(mesh.indices.end(), {base, base + 1, base + 3, base, base + 3, base + 2});
            };

            const int segments = (count - 1) * (mean_window > 1 ? 2 : 1) + 1;
            mesh.vertices.reserve(segments * 4);
            mesh.indices.reserve(segments * 6);
            for (int i = 1; i < count; ++i)
                segment(point(i - 1, data_[i - 1]), point(i, data_[i]), mean_window > 1 ? 1.f : LINE_WIDTH, raw_col);

            if (mean_window > 1) {
                double sum = data_.front();
                auto previous = point(0, data_.front());
                for (int i = 1; i < count; ++i) {
                    sum += data_[i];
                    if (i >= mean_window)
                        sum -= data_[i - mean_window];
                    const auto next = point(i, static_cast<float>(sum / std::min(i + 1, mean_window)));
                    segment(previous, next, LINE_WIDTH, line_col);
                    previous = next;
                }
            }
            if (evaluation && count <= 48) {
                for (int i = 0; i < count - 1; ++i) {
                    const auto pt = point(i, data_[i]);
                    segment({std::max(0.f, pt.x - 2.f), pt.y}, {pt.x + 2.f, pt.y}, 4.f, line_col);
                }
            }
            // A single evaluation is already useful, before there is a line.
            auto latest = point(count - 1, data_.back());
            const float marker = std::min(4.f, w);
            latest.x = std::min(latest.x - marker * 0.5f, w - marker);
            segment(latest, latest + Rml::Vector2f{marker, 0.f}, marker, line_col);

            line_geom_ = rm->MakeGeometry(std::move(mesh));
        }

        dirty_ = false;
    }

    void LossGraphElement::OnRender() {
        // The cached meshes contain palette colours, even after data stops arriving.
        const auto signature = rml_theme::currentThemeSignature();
        if (dirty_ || signature != theme_signature_) {
            theme_signature_ = signature;
            rebuild();
        }

        auto offset = GetAbsoluteOffset(Rml::BoxArea::Content);
        bg_geom_.Render(offset);
        grid_geom_.Render(offset);
        line_geom_.Render(offset);
    }

} // namespace lfs::vis::gui
