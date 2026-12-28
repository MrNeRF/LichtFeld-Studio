/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <algorithm>
#include <cmath>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <optional>
#include <string_view>

namespace lfs::rendering {

    enum class GaussianRasterBackend : int {
        ThreeDgs = 2,
        ThreeDgut = 3,
        // 3DGUT chain with exact pinhole ray-quadric evaluation, per-pixel hit distance
        // and exact tile bounds (falls back to 3DGUT on other camera models).
        RayQuad = 4,
    };

    enum class GaussianTransparencyMode : int {
        AlphaBlend = 0,
        Stochastic = 1,
        SteadySplats = 2,
    };

    inline constexpr int DEFAULT_STOCHASTIC_REFINEMENT_FRAMES = 16;

    inline bool isGaussianTransparencyModeId(const std::string_view id) {
        return id == "alpha_blend" || id == "stochastic" || id == "steady_splats";
    }

    inline std::string_view gaussianTransparencyModeId(const GaussianTransparencyMode mode) {
        switch (mode) {
        case GaussianTransparencyMode::Stochastic: return "stochastic";
        case GaussianTransparencyMode::SteadySplats: return "steady_splats";
        default: return "alpha_blend";
        }
    }

    inline GaussianTransparencyMode gaussianTransparencyModeFromId(const std::string_view id) {
        if (id == "stochastic")
            return GaussianTransparencyMode::Stochastic;
        if (id == "steady_splats")
            return GaussianTransparencyMode::SteadySplats;
        return GaussianTransparencyMode::AlphaBlend;
    }

    enum class DepthVisualizationMode : int {
        Palette = 0,
        Grayscale = 1,
    };

    // Ray-Quad runs on the 3DGUT pipelines, so it counts as a GUT backend.
    inline bool isGutBackend(const GaussianRasterBackend backend) {
        return backend == GaussianRasterBackend::ThreeDgut || backend == GaussianRasterBackend::RayQuad;
    }

    inline bool isRayQuadBackend(const GaussianRasterBackend backend) {
        return backend == GaussianRasterBackend::RayQuad;
    }

    inline bool isVkSplatBackend(const GaussianRasterBackend backend) {
        return backend == GaussianRasterBackend::ThreeDgs ||
               backend == GaussianRasterBackend::ThreeDgut ||
               backend == GaussianRasterBackend::RayQuad;
    }

    inline GaussianRasterBackend normalizeViewerRasterBackend(const GaussianRasterBackend backend,
                                                              const bool gut = false) {
        switch (backend) {
        case GaussianRasterBackend::ThreeDgs:
        case GaussianRasterBackend::ThreeDgut:
        case GaussianRasterBackend::RayQuad:
            return backend;
        }
        return gut ? GaussianRasterBackend::ThreeDgut : GaussianRasterBackend::ThreeDgs;
    }

    inline GaussianRasterBackend viewerRasterBackendForGutMode(const bool gut) {
        return gut ? GaussianRasterBackend::ThreeDgut : GaussianRasterBackend::ThreeDgs;
    }

    inline constexpr std::string_view THREE_DGS_BACKEND_ID = "3dgs";
    inline constexpr std::string_view THREE_DGUT_BACKEND_ID = "3dgut";
    inline constexpr std::string_view RAY_QUAD_BACKEND_ID = "rayquad";

    inline bool isGaussianRasterBackendId(const std::string_view id) {
        return id == THREE_DGS_BACKEND_ID || id == THREE_DGUT_BACKEND_ID || id == RAY_QUAD_BACKEND_ID;
    }

    inline std::string_view gaussianRasterBackendId(const GaussianRasterBackend backend) {
        if (isRayQuadBackend(backend))
            return RAY_QUAD_BACKEND_ID;
        return isGutBackend(backend) ? THREE_DGUT_BACKEND_ID : THREE_DGS_BACKEND_ID;
    }

    inline GaussianRasterBackend gaussianRasterBackendFromId(const std::string_view id) {
        if (id == RAY_QUAD_BACKEND_ID)
            return GaussianRasterBackend::RayQuad;
        return id == THREE_DGUT_BACKEND_ID ? GaussianRasterBackend::ThreeDgut
                                           : GaussianRasterBackend::ThreeDgs;
    }

    constexpr float DEFAULT_NEAR_PLANE = 0.1f;
    constexpr float DEFAULT_FAR_PLANE = 100000.0f;
    // Orthographic projection renders geometry at and behind the eye plane; share one
    // symmetric signed clipping interval across meshes, depth blitting, and point clouds.
    constexpr float ORTHO_NEAR_PLANE = -DEFAULT_FAR_PLANE;
    constexpr float DEFAULT_DEPTH_VIEW_MIN = DEFAULT_NEAR_PLANE;
    constexpr float DEFAULT_DEPTH_VIEW_MAX = 100.0f;
    constexpr float MAX_DEPTH_VIEW_DISTANCE = 10000.0f;

    [[nodiscard]] constexpr float defaultNearPlane(const bool orthographic) {
        return orthographic ? ORTHO_NEAR_PLANE : DEFAULT_NEAR_PLANE;
    }

    // Expands the positive perspective default near plane to ORTHO_NEAR_PLANE when used
    // with an orthographic frame, while preserving any explicit custom near plane.
    [[nodiscard]] constexpr float effectiveNearPlane(const bool orthographic, const float near_plane) {
        return orthographic && near_plane == DEFAULT_NEAR_PLANE ? ORTHO_NEAR_PLANE : near_plane;
    }

    [[nodiscard]] inline float effectiveFarPlane(const float far_plane) {
        return (std::isfinite(far_plane) && far_plane > 0.0f) ? far_plane : DEFAULT_FAR_PLANE;
    }

    [[nodiscard]] inline float effectiveFarPlane(const bool depth_clip_enabled, const float depth_clip_far) {
        return depth_clip_enabled ? effectiveFarPlane(depth_clip_far) : DEFAULT_FAR_PLANE;
    }
    // 35mm full-frame sensor dimensions
    constexpr float SENSOR_WIDTH_35MM = 36.0f;
    constexpr float SENSOR_HEIGHT_35MM = 24.0f;

    constexpr float MIN_FOCAL_LENGTH_MM = 10.0f;
    constexpr float MAX_FOCAL_LENGTH_MM = 200.0f;
    constexpr float DEFAULT_FOCAL_LENGTH_MM = 35.0f;

    // Orthographic zoom is stored as on-screen viewport pixels per world unit.
    constexpr float DEFAULT_ORTHO_SCALE = 100.0f;
    constexpr float MIN_VALID_ORTHO_SCALE = 1.0e-5f;
    // Interactive zoom range. Framing may go below the minimum to fit a very large scene.
    constexpr float MIN_ORTHO_SCALE = 1.0f;
    constexpr float MAX_ORTHO_SCALE = 10000.0f;

    [[nodiscard]] inline bool isValidOrthoScale(const float scale) {
        return std::isfinite(scale) && scale > MIN_VALID_ORTHO_SCALE;
    }

    // Every logical-zoom consumer resolves an unusable scale the same way.
    [[nodiscard]] inline float sanitizeOrthoScale(const float scale) {
        return isValidOrthoScale(scale) ? scale : DEFAULT_ORTHO_SCALE;
    }

    // Raster targets scaled below 1.0 can legally produce positive scales at or below
    // MIN_VALID_ORTHO_SCALE from a valid logical zoom; preserve any finite positive scale.
    [[nodiscard]] inline bool isValidRasterOrthoScale(const float scale) {
        return std::isfinite(scale) && scale > 0.0f;
    }

    [[nodiscard]] inline float sanitizeRasterOrthoScale(const float scale) {
        return isValidRasterOrthoScale(scale) ? scale : DEFAULT_ORTHO_SCALE;
    }

    // The stored zoom refers to the on-screen viewport height. A raster target of another
    // height (render scale, upscaling, previews, exports) shows the same world extent at
    // this scale. A non-positive height leaves the scale unchanged.
    [[nodiscard]] inline float orthoScaleForRasterHeight(const float viewport_scale,
                                                         const int raster_height,
                                                         const int viewport_height) {
        if (raster_height <= 0 || viewport_height <= 0 || raster_height == viewport_height)
            return viewport_scale;
        return static_cast<float>(static_cast<double>(viewport_scale) * raster_height / viewport_height);
    }

    // View depth is the signed distance along the camera's forward axis. Renderers publish
    // 1e9 and above (canonically EMPTY_VIEW_DEPTH = 1e10) for an empty pixel.
    constexpr float MAX_VALID_VIEW_DEPTH = 1.0e9f;
    constexpr float EMPTY_VIEW_DEPTH = 1.0e10f;

    // Perspective depth is positive. Orthographic depth is signed: the eye setback renders
    // geometry at and behind the eye plane, so -2, -1 and 0 are ordinary surface depths.
    [[nodiscard]] inline bool isValidViewDepth(const float depth, const bool orthographic) {
        return std::isfinite(depth) && std::abs(depth) < MAX_VALID_VIEW_DEPTH && (orthographic || depth > 0.0f);
    }

    enum class DepthStatus : unsigned char {
        Hit,         // view_depth is a surface depth
        Background,  // sampled, nothing there
        Pending,     // the sample is still being produced; ask again
        Unavailable, // no depth source for this pixel
    };

    // A depth query result. The status carries validity, so a signed orthographic depth
    // never collides with a failure value.
    struct DepthSample {
        DepthStatus status = DepthStatus::Unavailable;
        float view_depth = 0.0f;

        [[nodiscard]] static DepthSample makeHit(const float depth) { return {DepthStatus::Hit, depth}; }
        [[nodiscard]] static DepthSample background() { return {DepthStatus::Background, 0.0f}; }
        [[nodiscard]] static DepthSample pendingSample() { return {DepthStatus::Pending, 0.0f}; }
        [[nodiscard]] static DepthSample unavailable() { return {DepthStatus::Unavailable, 0.0f}; }

        // Classifies a raw view depth read from a renderer output.
        [[nodiscard]] static DepthSample fromViewDepth(const float depth, const bool orthographic) {
            return isValidViewDepth(depth, orthographic) ? makeHit(depth) : background();
        }

        [[nodiscard]] bool hit() const { return status == DepthStatus::Hit; }
        [[nodiscard]] bool pending() const { return status == DepthStatus::Pending; }
    };

    struct CameraIntrinsics {
        float focal_x = 0.0f;
        float focal_y = 0.0f;
        float center_x = 0.0f;
        float center_y = 0.0f;
    };

    inline float focalLengthToVFovRad(const float focal_mm) {
        return 2.0f * std::atan(SENSOR_HEIGHT_35MM / (2.0f * focal_mm));
    }

    inline float focalLengthToVFov(const float focal_mm) {
        return glm::degrees(focalLengthToVFovRad(focal_mm));
    }

    inline float vFovToFocalLength(const float vfov_degrees) {
        return SENSOR_HEIGHT_35MM / (2.0f * std::tan(glm::radians(vfov_degrees) * 0.5f));
    }

    inline glm::mat4 createProjectionMatrix(const glm::ivec2& viewport_size, const float fov_degrees,
                                            const bool orthographic, const float ortho_scale,
                                            const float near_plane,
                                            const float far_plane = DEFAULT_FAR_PLANE) {
        const float aspect = static_cast<float>(viewport_size.x) / viewport_size.y;
        if (orthographic) {
            const float scale = sanitizeRasterOrthoScale(ortho_scale);
            const float half_width = viewport_size.x / (2.0f * scale);
            const float half_height = viewport_size.y / (2.0f * scale);
            return glm::ortho(-half_width, half_width, -half_height, half_height, near_plane, far_plane);
        }
        return glm::perspective(glm::radians(fov_degrees), aspect, near_plane, far_plane);
    }

    inline glm::mat4 createProjectionMatrix(const glm::ivec2& viewport_size, const float fov_degrees,
                                            const bool orthographic, const float ortho_scale) {
        return createProjectionMatrix(viewport_size, fov_degrees, orthographic, ortho_scale,
                                      defaultNearPlane(orthographic), DEFAULT_FAR_PLANE);
    }

    // True for an affine (parallel) projection matrix: w stays 1 and no row divides by depth.
    [[nodiscard]] inline bool isOrthographicProjection(const glm::mat4& projection) {
        constexpr float EPSILON = 1.0e-4f;
        return std::abs(projection[3][3] - 1.0f) < EPSILON &&
               std::abs(projection[0][3]) < EPSILON &&
               std::abs(projection[1][3]) < EPSILON &&
               std::abs(projection[2][3]) < EPSILON;
    }

    inline glm::mat4 createProjectionMatrixFromFocal(const glm::ivec2& viewport_size, const float focal_length_mm,
                                                     const bool orthographic, const float ortho_scale,
                                                     const float near_plane,
                                                     const float far_plane = DEFAULT_FAR_PLANE) {
        const float vfov = focalLengthToVFov(focal_length_mm);
        return createProjectionMatrix(viewport_size, vfov, orthographic, ortho_scale, near_plane, far_plane);
    }

    inline glm::mat4 createProjectionMatrixFromFocal(const glm::ivec2& viewport_size, const float focal_length_mm,
                                                     const bool orthographic, const float ortho_scale) {
        return createProjectionMatrixFromFocal(viewport_size, focal_length_mm, orthographic, ortho_scale,
                                               defaultNearPlane(orthographic), DEFAULT_FAR_PLANE);
    }

} // namespace lfs::rendering
