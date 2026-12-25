/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "rendering/render_constants.hpp"

#include <cmath>
#include <glm/glm.hpp>
#include <limits>

namespace lfs::vis::gui {

    [[nodiscard]] inline glm::vec3 gizmoSafeNormalize(const glm::vec3& v, const glm::vec3& fallback) {
        const float len2 = v.x * v.x + v.y * v.y + v.z * v.z;
        if (len2 <= std::numeric_limits<float>::epsilon() || !std::isfinite(len2)) {
            return fallback;
        }
        return v / std::sqrt(len2);
    }

    [[nodiscard]] inline glm::vec3 gizmoCameraForward(const glm::mat4& view) {
        return gizmoSafeNormalize(
            -glm::vec3(view[0][2], view[1][2], view[2][2]),
            glm::vec3(0.0f, 0.0f, -1.0f));
    }

    [[nodiscard]] inline glm::vec3 gizmoCameraRight(const glm::mat4& view) {
        return gizmoSafeNormalize(
            glm::vec3(view[0][0], view[1][0], view[2][0]),
            glm::vec3(1.0f, 0.0f, 0.0f));
    }

    [[nodiscard]] inline glm::vec3 gizmoCameraUp(const glm::mat4& view) {
        return gizmoSafeNormalize(
            glm::vec3(view[0][1], view[1][1], view[2][1]),
            glm::vec3(0.0f, 1.0f, 0.0f));
    }

    // High-precision ray unprojection for gizmos. Orthographic rays are parallel and anchored
    // at pivot_world + view-plane offset rather than unprojecting near/far clip planes, avoiding
    // float32 precision collapse at large far distances or high zoom.
    [[nodiscard]] inline bool unprojectGizmoRay(const glm::mat4& view,
                                                const glm::mat4& projection,
                                                const glm::vec2& viewport_pos,
                                                const glm::vec2& viewport_size,
                                                const glm::vec3& pivot_world,
                                                const glm::vec2& mouse,
                                                glm::vec3& origin,
                                                glm::vec3& direction) {
        if (viewport_size.x <= 0.0f || viewport_size.y <= 0.0f) {
            return false;
        }

        const float ndc_x = ((mouse.x - viewport_pos.x) / viewport_size.x) * 2.0f - 1.0f;
        const float ndc_y = 1.0f - ((mouse.y - viewport_pos.y) / viewport_size.y) * 2.0f;

        if (lfs::rendering::isOrthographicProjection(projection)) {
            const float scale_x = projection[0][0];
            const float scale_y = projection[1][1];
            const glm::vec4 pivot_clip = projection * (view * glm::vec4(pivot_world, 1.0f));
            if (std::abs(scale_x) <= std::numeric_limits<float>::epsilon() ||
                std::abs(scale_y) <= std::numeric_limits<float>::epsilon() ||
                !std::isfinite(pivot_clip.x) || !std::isfinite(pivot_clip.y)) {
                return false;
            }
            origin = pivot_world +
                     gizmoCameraRight(view) * ((ndc_x - pivot_clip.x) / scale_x) +
                     gizmoCameraUp(view) * ((ndc_y - pivot_clip.y) / scale_y);
            direction = gizmoCameraForward(view);
            return true;
        }

        // Clip-space depth runs over [0, 1] (GLM_FORCE_DEPTH_ZERO_TO_ONE).
        const glm::mat4 inv_vp = glm::inverse(projection * view);
        glm::vec4 near_point = inv_vp * glm::vec4(ndc_x, ndc_y, 0.0f, 1.0f);
        glm::vec4 far_point = inv_vp * glm::vec4(ndc_x, ndc_y, 1.0f, 1.0f);
        if (std::abs(near_point.w) <= std::numeric_limits<float>::epsilon() ||
            std::abs(far_point.w) <= std::numeric_limits<float>::epsilon()) {
            return false;
        }

        near_point /= near_point.w;
        far_point /= far_point.w;
        origin = glm::vec3(near_point);
        direction = gizmoSafeNormalize(glm::vec3(far_point - near_point), gizmoCameraForward(view));
        return true;
    }

} // namespace lfs::vis::gui
