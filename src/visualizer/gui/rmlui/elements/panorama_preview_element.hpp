/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <RmlUi/Core/Element.h>
#include <RmlUi/Core/EventListener.h>
#include <RmlUi/Core/Geometry.h>
#include <RmlUi/Core/Texture.h>
#include <core/export.hpp>

#include <array>
#include <slam/recording.hpp>

namespace lfs::vis::gui {

    class LFS_VIS_API PanoramaPreviewElement final : public Rml::Element, private Rml::EventListener {
    public:
        explicit PanoramaPreviewElement(const Rml::String& tag);
        ~PanoramaPreviewElement() override;
        void setSource(const Rml::String& source, int rotation);
        void setLenses(const std::array<Rml::String, 2>& sources,
                       const std::shared_ptr<const slam::RecordingPreviewCalibration>& calibration);
        void clearSources();
        void resetView();
        void copyViewFrom(const PanoramaPreviewElement& other);

    protected:
        void OnRender() override;
        void OnResize() override;
        void OnAttributeChange(const Rml::ElementAttributes& changed) override;

    private:
        void ProcessEvent(Rml::Event& event) override;
        void zoom(Rml::Event& event);
        Rml::String source_;
        std::array<Rml::String, 2> lenses_;
        std::array<Rml::String, 2> texture_sources_;
        std::array<Rml::Texture, 2> textures_;
        std::array<Rml::Geometry, 2> geometry_;
        bool dual_ = false;
        std::shared_ptr<const slam::RecordingPreviewCalibration> calibration_;
        Rml::Vector2f pointer_;
        int orbit_button_ = -1;
        float yaw_ = 0.0f;
        float pitch_ = 0.0f;
        float fov_ = 1.4f;
        int rotation_ = 0;
        int virtual_lens_ = -1;
        bool dirty_ = true;
    };

} // namespace lfs::vis::gui
