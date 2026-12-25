/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/export.hpp"
#include <glm/vec4.hpp>
#include <memory>
#include <optional>

namespace lfs::core {
    class Camera;
}
namespace lfs::vis {
    // Transient viewport presentation, retained only while the camera exists.
    struct CameraFrustumStyle {
        float scale = 1.0f;
        std::optional<glm::vec4> color;
        bool always_visible = false;
        float displayScale(float global_scale) const {
            return scale * (always_visible && global_scale <= 0.0f ? 0.08f : global_scale);
        }
        bool visible(bool show_frustums) const { return always_visible || show_frustums; }
    };
    LFS_VIS_API void setCameraFrustumStyle(const std::shared_ptr<const core::Camera>& camera, CameraFrustumStyle style);
    LFS_VIS_API CameraFrustumStyle cameraFrustumStyle(const core::Camera& camera);
} // namespace lfs::vis
