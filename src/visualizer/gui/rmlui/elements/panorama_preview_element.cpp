/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/rmlui/elements/panorama_preview_element.hpp"
#include "rendering/panorama_lens_math.hpp"
#include "visualizer/core/services.hpp"
#include "visualizer/input/input_controller.hpp"
#include "visualizer/window/window_manager.hpp"

#include <RmlUi/Core/Event.h>
#include <RmlUi/Core/RenderManager.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <utility>
#include <vector>

namespace lfs::vis::gui {

    namespace {
        using rendering::envmath::kPi;

        int pointerModifiers(const Rml::Event& event) {
            return (event.GetParameter("shift_key", 0) ? input::MODIFIER_SHIFT : 0) |
                   (event.GetParameter("ctrl_key", 0) ? input::MODIFIER_CTRL : 0) |
                   (event.GetParameter("alt_key", 0) ? input::MODIFIER_ALT : 0) |
                   (event.GetParameter("meta_key", 0) ? input::MODIFIER_SUPER : 0);
        }

        float smoothTransition(const float x) {
            const float t = std::clamp(x, 0.0f, 1.0f);
            return t * t * (3.0f - 2.0f * t);
        }

        float planetFraction(const float fov) {
            return smoothTransition((fov - kPi) / (0.65f * kPi));
        }

        struct Sample {
            Rml::Vector2f position;
            Rml::Vector2f uv;
        };

        // Split triangles crossing the longitude seam so a clamped texture
        // samples the adjacent edges instead of interpolating across the frame.
        void addTriangle(Rml::Mesh& mesh, std::array<Sample, 3> samples, const int rotation) {
            const auto emit = [&](const Sample* vertices, const int count, const float shift) {
                if (count < 3)
                    return;
                const int start = static_cast<int>(mesh.vertices.size());
                for (int i = 0; i < count; ++i) {
                    const auto& sample = vertices[i];
                    const float u = sample.uv.x - shift;
                    const float v = sample.uv.y;
                    auto uv = Rml::Vector2f{u, v};
                    switch (rotation) {
                    case 90: uv = {1.0f - v, u}; break;
                    case 180: uv = {1.0f - u, 1.0f - v}; break;
                    case 270: uv = {v, 1.0f - u}; break;
                    }
                    mesh.vertices.push_back({sample.position, {255, 255, 255, 255}, uv});
                }
                for (int i = 1; i + 1 < count; ++i)
                    mesh.indices.insert(mesh.indices.end(), {start, start + i, start + i + 1});
            };

            const auto [lo, hi] = std::ranges::minmax_element(samples, {}, [](const Sample& s) { return s.uv.x; });
            if (hi->uv.x - lo->uv.x <= 0.5f) {
                emit(samples.data(), 3, 0.0f);
                return;
            }

            for (auto& sample : samples)
                if (sample.uv.x < 0.5f)
                    sample.uv.x += 1.0f;

            for (const bool right : {false, true}) {
                std::array<Sample, 4> clipped;
                int count = 0;
                for (int i = 0; i < 3; ++i) {
                    const auto& a = samples[i];
                    const auto& b = samples[(i + 1) % 3];
                    const bool inside_a = right ? a.uv.x >= 1.0f : a.uv.x < 1.0f;
                    const bool inside_b = right ? b.uv.x >= 1.0f : b.uv.x < 1.0f;
                    if (inside_a)
                        clipped[count++] = a;
                    if (inside_a != inside_b) {
                        const float t = (1.0f - a.uv.x) / (b.uv.x - a.uv.x);
                        clipped[count++] = {a.position + (b.position - a.position) * t,
                                            {1.0f, std::lerp(a.uv.y, b.uv.y, t)}};
                    }
                }
                emit(clipped.data(), count, right ? 1.0f : 0.0f);
            }
        }

        Rml::Mesh virtualLensMesh(const Rml::Vector2f size, const int lens) {
            using namespace rendering::envmath;
            constexpr int regular_rings = 32;
            constexpr int sectors = 128;
            constexpr float pole_radius = 0.5f * (kPi * 0.5f) / kVirtualLensHalfFov;
            constexpr int pole_ring = static_cast<int>(2.0f * pole_radius * regular_rings) + 1;
            const float side = std::min(size.x, size.y);
            const auto corner = (size - Rml::Vector2f(side, side)) * 0.5f;
            struct LensSample {
                Sample sample;
                bool pole;
            };
            const auto sample = [&](const int ring, const int sector) {
                const int azimuth = sector % sectors;
                const float angle = 2.0f * kPi * static_cast<float>(azimuth) / sectors;
                const float radius = ring == pole_ring ? pole_radius
                                                       : 0.5f * static_cast<float>(ring - (ring > pole_ring)) / regular_rings;
                const bool pole = ring == pole_ring && (azimuth == sectors / 4 || azimuth == 3 * sectors / 4);
                const Rml::Vector2f uv = pole
                                             ? Rml::Vector2f{0.5f, 0.5f + (azimuth == sectors / 4 ? radius : -radius)}
                                             : Rml::Vector2f{0.5f + radius * std::cos(angle), 0.5f + radius * std::sin(angle)};
                const auto source = equirectUvForDirection(*virtualLensDirection(lens, uv.x, uv.y));
                return LensSample{{corner + uv * side, {source.u, source.v}}, pole};
            };

            Rml::Mesh mesh;
            const auto emit = [&](const std::array<LensSample, 3>& triangle) {
                std::array<Sample, 3> samples{triangle[0].sample, triangle[1].sample, triangle[2].sample};
                for (int i = 0; i < 3; ++i) {
                    if (!triangle[i].pole)
                        continue;
                    // Longitude at either pole is undefined. Interpolate within this wedge.
                    const float u = samples[(i + 1) % 3].uv.x;
                    const float delta = std::remainder(samples[(i + 2) % 3].uv.x - u, 1.0f);
                    const float midpoint = u + 0.5f * delta;
                    samples[i].uv.x = midpoint - std::floor(midpoint);
                    samples[i].uv.y = samples[i].position.y < size.y * 0.5f ? 0.0f : 1.0f;
                }
                addTriangle(mesh, samples, 0);
            };
            for (int ring = 0; ring <= regular_rings; ++ring) {
                for (int sector = 0; sector < sectors; ++sector) {
                    const auto a = sample(ring, sector);
                    const auto b = sample(ring + 1, sector);
                    const auto c = sample(ring + 1, sector + 1);
                    emit({a, b, c});
                    if (ring != 0)
                        emit({a, c, sample(ring, sector + 1)});
                }
            }
            return mesh;
        }

        using rendering::envmath::Vec3;
        struct RaySample {
            Rml::Vector2f position;
            Vec3 ray;
            Rml::Vector2f uv;
        };

        // Display-only projection for an opposed pair of circular fisheyes.
        // Cut the mesh at the lens boundary; neither image samples across it.
        bool addLensTriangle(Rml::Mesh& mesh, const std::array<RaySample, 3>& triangle, const int lens,
                             const slam::RecordingPreviewLens* calibration) {
            constexpr float overlap = slam::kRecordingPreviewLensOverlap;
            constexpr float effective_half_fov = 0.5f * kPi + 0.065f;
            const float sign = lens == 0 ? -1.0f : 1.0f;
            const auto emit = [&](const RaySample& sample) -> bool {
                const auto& ray = sample.ray;
                const float radial = std::hypot(ray.x, ray.y);
                const float forward = sign * ray.z;
                const float angle = std::atan2(radial, forward);
                const float scale = radial > 0.0f ? 0.485f * angle / (effective_half_fov * radial) : 0.0f;
                auto uv = Rml::Vector2f{0.5f - sign * ray.x * scale, 0.5f - ray.y * scale};
                if (calibration) {
                    // Clipped vertices interpolate chord positions in ray space.
                    const auto unit = rendering::envmath::normalized(ray);
                    const auto point = calibration->project({unit.x, unit.y, unit.z});
                    if (!std::isfinite(point[0]) || !std::isfinite(point[1]))
                        return false;
                    uv = {point[0], point[1]};
                }
                const float opacity = lens == 0 ? 1.0f : std::clamp((forward + overlap) / (2.0f * overlap), 0.0f, 1.0f);
                const auto alpha = static_cast<unsigned char>(std::lround(255.0f * opacity));
                mesh.vertices.push_back({sample.position, {alpha, alpha, alpha, alpha}, uv});
                return true;
            };

            const auto clip = [&](const std::span<const RaySample> polygon, const float boundary,
                                  const float direction, std::array<RaySample, 5>& output) {
                size_t count = 0;
                for (size_t i = 0; i < polygon.size(); ++i) {
                    const auto& a = polygon[i];
                    const auto& b = polygon[(i + 1) % polygon.size()];
                    const float sa = direction * (sign * a.ray.z - boundary);
                    const float sb = direction * (sign * b.ray.z - boundary);
                    if (sa >= 0.0f)
                        output[count++] = a;
                    if ((sa >= 0.0f) != (sb >= 0.0f)) {
                        const float t = sa / (sa - sb);
                        auto ray = rendering::envmath::mix(a.ray, b.ray, t);
                        if (calibration) {
                            // Keep clipped directions on the spherical seam. Normalizing the
                            // chord alone moves its direction past the angular boundary.
                            const float radial = std::hypot(ray.x, ray.y);
                            if (radial > 0.0f) {
                                const float scale = std::sqrt(1.0f - boundary * boundary) / radial;
                                ray = {ray.x * scale, ray.y * scale, sign * boundary};
                            }
                        }
                        output[count++] = {a.position + (b.position - a.position) * t, ray, {}};
                    }
                }
                return std::span<const RaySample>{output.data(), count};
            };
            const auto emitPolygon = [&](const std::span<const RaySample> polygon) -> bool {
                if (polygon.size() < 3)
                    return true;
                const int start = static_cast<int>(mesh.vertices.size());
                for (const auto& sample : polygon)
                    if (!emit(sample))
                        return false;
                const int end = static_cast<int>(mesh.vertices.size());
                for (int i = start + 1; i + 1 < end; ++i)
                    mesh.indices.insert(mesh.indices.end(), {start, i, i + 1});
                return true;
            };

            std::array<RaySample, 5> visible;
            const auto polygon = clip(triangle, -overlap, 1.0f, visible);
            if (lens == 0)
                return emitPolygon(polygon);

            // Split exactly where the base lens ends. Across that edge the
            // overlay must already be opaque, even on coarse mesh triangles.
            std::array<RaySample, 5> region;
            return emitPolygon(clip(polygon, overlap, -1.0f, region)) &&
                   emitPolygon(clip(polygon, overlap, 1.0f, region));
        }

        std::array<Rml::Mesh, 2> panoramaMeshes(Rml::Vector2f size, float yaw, float pitch, float fov,
                                                int rotation, bool dual,
                                                const slam::RecordingPreviewCalibration* calibration) {
            using namespace rendering::envmath;
            constexpr int columns = 64;
            constexpr int rows = 32;
            constexpr float perspective_end = 0.5f * kPi;
            constexpr float stereo_end = (140.0f / 180.0f) * kPi;
            const float stereo = smoothTransition((fov - perspective_end) / (stereo_end - perspective_end));
            const float planet = planetFraction(fov);
            const float axis = std::lerp(std::max(size.x, size.y), std::min(size.x, size.y), planet);
            const float span_x = size.x / axis;
            const float span_y = size.y / axis;
            const float perspective_scale = std::tan(std::min(fov, perspective_end) * 0.5f);
            const float stereo_scale = std::tan(std::max(fov, stereo_end) * 0.25f);
            const float cp = std::cos(pitch);
            const float sp = std::sin(pitch);
            const float cy = std::cos(yaw);
            const float sy = std::sin(yaw);

            std::vector<RaySample> samples;
            samples.reserve((columns + 1) * (rows + 1));
            for (int row = 0; row <= rows; ++row) {
                const float v = float(row) / rows;
                const float y = (1.0f - 2.0f * v) * span_y;
                for (int col = 0; col <= columns; ++col) {
                    const float u = float(col) / columns;
                    const float x = (2.0f * u - 1.0f) * span_x;
                    // Interpolate ray angles, keeping the image continuous as we
                    // leave the perspective range and point toward the nadir.
                    const float radius = std::hypot(x, y);
                    const float angle = std::lerp(std::atan(radius * perspective_scale),
                                                  2.0f * std::atan(radius * stereo_scale), stereo);
                    const float radial_scale = radius > 0.0f ? std::sin(angle) / radius : 0.0f;
                    const float forward = std::cos(angle);
                    const auto ray = rotateAroundYCosSin(
                        {x * radial_scale, y * radial_scale * cp + forward * sp,
                         y * radial_scale * sp - forward * cp},
                        cy, sy);
                    const auto uv = dual ? EquirectUv{} : equirectUvForDirection(ray);
                    samples.push_back({{u * size.x, v * size.y}, ray, {uv.u, uv.v}});
                }
            }

            std::array<Rml::Mesh, 2> meshes;
            const auto emit = [&](int a, int b, int c) -> bool {
                const std::array triangle{samples[a], samples[b], samples[c]};
                if (dual) {
                    for (int i = 0; i < 2; ++i)
                        if (!addLensTriangle(meshes[i], triangle, i, calibration ? &(*calibration)[i] : nullptr))
                            return false;
                } else {
                    std::array<Sample, 3> projected;
                    for (int i = 0; i < 3; ++i)
                        projected[i] = {triangle[i].position, triangle[i].uv};
                    addTriangle(meshes[0], projected, rotation);
                }
                return true;
            };
            for (int row = 0; row < rows; ++row) {
                for (int col = 0; col < columns; ++col) {
                    const int top = row * (columns + 1) + col;
                    const int bottom = top + columns + 1;
                    if (!emit(top, top + 1, bottom) || !emit(top + 1, bottom + 1, bottom))
                        return panoramaMeshes(size, yaw, pitch, fov, rotation, dual, nullptr);
                }
            }
            return meshes;
        }
    } // namespace

    PanoramaPreviewElement::PanoramaPreviewElement(const Rml::String& tag) : Element(tag) {
        SetAttribute("data-pointer-drag", "any");
        for (const auto id : {Rml::EventId::Mousedown, Rml::EventId::Mouseup,
                              Rml::EventId::Mousemove, Rml::EventId::Dblclick, Rml::EventId::Mousescroll})
            AddEventListener(id, this);
    }

    PanoramaPreviewElement::~PanoramaPreviewElement() {
        for (const auto id : {Rml::EventId::Mousedown, Rml::EventId::Mouseup,
                              Rml::EventId::Mousemove, Rml::EventId::Dblclick, Rml::EventId::Mousescroll})
            RemoveEventListener(id, this);
    }

    void PanoramaPreviewElement::zoom(Rml::Event& event) {
        const float wheel = event.GetParameter("wheel_delta_y", 0.0f);
        if (!std::isfinite(wheel) || wheel == 0.0f)
            return;
        const auto* const window = services().windowOrNull();
        const auto* const controller = window ? window->inputController() : nullptr;
        if (!controller || controller->scrollActionForPointer(pointerModifiers(event)) != input::Action::CAMERA_ZOOM)
            return;
        const float previous_planet = planetFraction(fov_);
        // A wheel notch changes image scale by a constant ratio in the
        // stereographic range, where equal FOV steps would accelerate zoom.
        const float scale = std::tan(fov_ * 0.25f) * std::exp(wheel * 0.12f);
        fov_ = std::clamp(4.0f * std::atan(scale), 0.40f, kPi * (320.0f / 180.0f));
        const float tilt = (planetFraction(fov_) - previous_planet) * (0.5f * kPi);
        pitch_ = std::clamp(pitch_ - tilt, -0.5f * kPi, 0.5f * kPi);
        dirty_ = true;
        event.StopPropagation();
        DispatchEvent("change", {});
    }

    void PanoramaPreviewElement::setSource(const Rml::String& source, const int rotation) {
        if (source_ != source) {
            source_ = source;
            texture_sources_[0].clear();
            textures_[0] = {};
        }
        texture_sources_[1].clear();
        textures_[1] = {};
        lenses_ = {};
        if (dual_ || rotation_ != rotation) {
            dual_ = false;
            calibration_.reset();
            rotation_ = rotation;
            dirty_ = true;
        }
    }

    void PanoramaPreviewElement::setLenses(
        const std::array<Rml::String, 2>& sources,
        const std::shared_ptr<const slam::RecordingPreviewCalibration>& calibration) {
        source_.clear();
        for (size_t i = 0; i < lenses_.size(); ++i) {
            if (lenses_[i] != sources[i]) {
                lenses_[i] = sources[i];
                texture_sources_[i].clear();
                textures_[i] = {};
            }
        }
        if (!dual_ || calibration_ != calibration) {
            dual_ = true;
            calibration_ = calibration;
            dirty_ = true;
        }
    }

    void PanoramaPreviewElement::clearSources() {
        source_.clear();
        lenses_ = {};
        texture_sources_ = {};
        textures_ = {};
        geometry_ = {};
        calibration_.reset();
        dual_ = false;
        dirty_ = true;
    }

    void PanoramaPreviewElement::resetView() {
        yaw_ = pitch_ = 0.0f;
        fov_ = 1.4f;
        dirty_ = true;
    }

    void PanoramaPreviewElement::copyViewFrom(const PanoramaPreviewElement& other) {
        yaw_ = other.yaw_;
        pitch_ = other.pitch_;
        fov_ = other.fov_;
        dirty_ = true;
    }

    void PanoramaPreviewElement::OnResize() { dirty_ = true; }

    void PanoramaPreviewElement::OnAttributeChange(const Rml::ElementAttributes& changed) {
        Rml::Element::OnAttributeChange(changed);
        if (changed.find("virtual-lens") != changed.end()) {
            virtual_lens_ = GetAttribute<int>("virtual-lens", -1);
            dirty_ = true;
        }
        if (virtual_lens_ >= 0)
            setSource(GetAttribute<Rml::String>("source", ""), 0);
    }

    void PanoramaPreviewElement::OnRender() {
        auto* const manager = GetRenderManager();
        const auto size = GetBox().GetSize(Rml::BoxArea::Content);
        if (!manager || size.x <= 0.0f || size.y <= 0.0f)
            return;
        if (dual_ ? lenses_[0].empty() || lenses_[1].empty() : source_.empty())
            return;
        if (dirty_) {
            if (virtual_lens_ == 0 || virtual_lens_ == 1) {
                geometry_[0] = manager->MakeGeometry(virtualLensMesh(size, virtual_lens_));
                geometry_[1] = {};
            } else {
                auto meshes = panoramaMeshes(size, yaw_, pitch_, fov_, rotation_, dual_, calibration_.get());
                for (size_t i = 0; i < meshes.size(); ++i)
                    geometry_[i] = meshes[i].indices.empty() ? Rml::Geometry{} : manager->MakeGeometry(std::move(meshes[i]));
            }
            dirty_ = false;
        }
        const auto offset = GetAbsoluteOffset(Rml::BoxArea::Content);
        const size_t count = dual_ ? lenses_.size() : 1;
        for (size_t i = 0; i < count; ++i) {
            const auto& src = dual_ ? lenses_[i] : source_;
            if (texture_sources_[i] != src || !textures_[i]) {
                textures_[i] = manager->LoadTexture(src);
                texture_sources_[i] = textures_[i] ? src : Rml::String{};
            }
            if (textures_[i])
                geometry_[i].Render(offset, textures_[i]);
        }
    }

    void PanoramaPreviewElement::ProcessEvent(Rml::Event& event) {
        const auto id = event.GetId();
        if (id == Rml::EventId::Mousescroll) {
            zoom(event);
            return;
        }
        const Rml::Vector2f position{event.GetParameter("mouse_x", 0.0f),
                                     event.GetParameter("mouse_y", 0.0f)};
        if (id == Rml::EventId::Mousedown) {
            orbit_button_ = -1;
            const int button = event.GetParameter("button", -1);
            const auto* const window = services().windowOrNull();
            const auto* const controller = window ? window->inputController() : nullptr;
            if (controller && button >= 0 && button < 3 &&
                controller->dragActionForPointer(static_cast<input::MouseButton>(button), pointerModifiers(event)) ==
                    input::Action::CAMERA_ORBIT) {
                orbit_button_ = button;
                pointer_ = position;
                event.StopPropagation();
            }
            return;
        }
        if (id == Rml::EventId::Mouseup && event.GetParameter("button", -1) == orbit_button_) {
            orbit_button_ = -1;
            event.StopPropagation();
            return;
        }
        if (id == Rml::EventId::Mousemove && orbit_button_ >= 0 &&
            event.GetParameter("captured_button", -1) == orbit_button_) {
            const auto delta = position - std::exchange(pointer_, position);
            const auto size = GetBox().GetSize(Rml::BoxArea::Content);
            const float scale = std::min(fov_, kPi * 0.67f) / std::max({size.x, size.y, 1.0f});
            yaw_ = std::remainder(yaw_ + delta.x * scale, 2.0f * kPi);
            pitch_ = std::clamp(pitch_ + delta.y * scale, -0.5f * kPi, 0.5f * kPi);
        } else if (id == Rml::EventId::Dblclick) {
            resetView();
        } else {
            return;
        }
        dirty_ = true;
        event.StopPropagation();
        DispatchEvent("change", {});
    }

} // namespace lfs::vis::gui
