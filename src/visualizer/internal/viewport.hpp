/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "input/navigation_gestures.hpp"
#include "input/navigation_movement.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/render_constants.hpp"
#include "visualizer/navigation_up_axis.hpp"
#include "visualizer/preferences.hpp"
#include <algorithm>
#include <chrono>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#define GLM_ENABLE_EXPERIMENTAL
#include <cmath>
#include <glm/gtc/constants.hpp>
#include <glm/gtx/norm.hpp>
#include <iostream>
#include <limits>
#include <optional>

class Viewport {
    class CameraMotion {
    public:
        glm::vec2 prePos;
        float zoomSpeed = kDefaultZoomSpeed;
        float maxZoomSpeed = 100.0f;
        float rotateSpeed = 0.001f;
        float rotateCenterSpeed = 0.002f;
        float rotateRollSpeed = 0.01f;
        // Serialized project coefficient. Its default represents unit gain.
        static constexpr float kDefaultTranslateSpeed = 0.0005f;
        static constexpr float kPerspectivePanGain = 0.6f;
        float translateSpeed = kDefaultTranslateSpeed;
        float wasdSpeed = 10.0f;
        float maxWasdSpeed = 100.0f;
        bool isOrbiting = false;

        // Multiplicative steps: the ranges span three orders of magnitude, so
        // linear increments would need hundreds of keypresses to traverse them.
        static constexpr float kSpeedStepFactor = 1.2f;

        void increaseWasdSpeed() { wasdSpeed = std::min(wasdSpeed * kSpeedStepFactor, maxWasdSpeed); }
        void decreaseWasdSpeed() { wasdSpeed = std::max(wasdSpeed / kSpeedStepFactor, 1.0f); }
        float getWasdSpeed() const { return wasdSpeed; }
        float getMaxWasdSpeed() const { return maxWasdSpeed; }
        void setWasdSpeed(const float speed) { wasdSpeed = std::clamp(speed, 1.0f, maxWasdSpeed); }

        void increaseZoomSpeed() { zoomSpeed = std::min(zoomSpeed * kSpeedStepFactor, maxZoomSpeed); }
        void decreaseZoomSpeed() { zoomSpeed = std::max(zoomSpeed / kSpeedStepFactor, 1.0f); }
        float getZoomSpeed() const { return zoomSpeed; }
        float getMaxZoomSpeed() const { return maxZoomSpeed; }
        void setZoomSpeed(const float speed) { zoomSpeed = std::clamp(speed, 1.0f, maxZoomSpeed); }

        // Camera state
        glm::vec3 t = glm::vec3(-5.657f, 3.0f, -5.657f);
        glm::vec3 pivot = glm::vec3(0.0f);
        glm::mat3 R = computeLookAtRotation(t, pivot); // Look at pivot from t
        std::chrono::steady_clock::time_point pivot_set_time{};

        // Home position
        glm::vec3 home_t = glm::vec3(-5.657f, 3.0f, -5.657f);
        glm::vec3 home_pivot = glm::vec3(0.0f);
        glm::mat3 home_R = computeLookAtRotation(home_t, home_pivot);
        bool home_saved = true;
        // Vertical world extent of the home view when it was saved in orthographic
        // projection. Wheel zoom there leaves the pose untouched, so the pose alone cannot
        // restore the framing. Empty for homes saved without it (older projects, perspective).
        std::optional<float> home_ortho_extent_world;

        CameraMotion() = default;

        lfs::vis::NavigationUpAxis navigationUpAxis() const { return navigation_up_axis_; }
        glm::vec3 navigationUp() const { return lfs::vis::navigationFrame(navigation_up_axis_)[1]; }
        void setNavigationUpAxis(lfs::vis::NavigationUpAxis axis) {
            if (navigation_up_axis_ == axis)
                return;
            clearTransientMotion();
            resetRollTarget();
            navigation_up_axis_ = axis;
            drone_synced = false;
        }

        // Compute camera-to-world rotation that looks from 'from' toward 'to'
        static glm::mat3 computeLookAtRotation(const glm::vec3& from, const glm::vec3& to) {
            return lfs::rendering::makeVisualizerLookAtRotation(from, to);
        }

        void saveHomePosition(const std::optional<float> ortho_extent_world = std::nullopt) {
            home_R = R;
            home_t = t;
            home_pivot = pivot;
            home_saved = true;
            home_ortho_extent_world =
                ortho_extent_world && std::isfinite(*ortho_extent_world) && *ortho_extent_world > 0.0f
                    ? ortho_extent_world
                    : std::nullopt;
        }

        // Restore the built-in home that Shift+H replaces.
        void resetHomePosition() {
            const CameraMotion defaults{};
            home_R = defaults.home_R;
            home_t = defaults.home_t;
            home_pivot = defaults.home_pivot;
            home_saved = true;
            home_ortho_extent_world.reset();
        }

        void resetToHome() {
            R = home_R;
            t = home_t;
            pivot = home_pivot;
            resetRollTarget();
            clearTransientMotion();
        }

        void resetRollTarget() { roll_target = 0.0f; }

        // Focus camera on bounding box (accepts focal length in mm)
        void focusOnBounds(const glm::vec3& bounds_min, const glm::vec3& bounds_max,
                           float focal_length_mm = lfs::rendering::DEFAULT_FOCAL_LENGTH_MM,
                           float padding = 1.2f) {
            static constexpr float MIN_BOUNDS_DIAGONAL = 0.001f;

            const glm::vec3 center = (bounds_min + bounds_max) * 0.5f;
            const float diagonal = glm::length(bounds_max - bounds_min);
            if (diagonal < MIN_BOUNDS_DIAGONAL)
                return;

            const float vfov_rad = lfs::rendering::focalLengthToVFovRad(focal_length_mm);
            const float half_fov = vfov_rad * 0.5f;
            const float distance = (diagonal * 0.5f * padding) / std::tan(half_fov);

            const glm::vec3 backward = lfs::rendering::cameraBackward(R);
            t = center + backward * distance;
            pivot = center;
            R = lfs::rendering::makeVisualizerLookAtRotation(t, pivot, navigationUp());
            resetRollTarget();
            clearTransientMotion();
        }

        // Orthographic framing. Moving the camera back does not change a parallel
        // projection, so the bounds are fitted by zoom: the eight corners are measured
        // along the camera's right and up axes and the returned scale (viewport pixels per
        // world unit) fits them into panel_size with the padding. The camera keeps its
        // orientation, is centered on the bounds and stays clear of them along the view
        // axis. Returns nothing, and changes nothing, for degenerate bounds or panels.
        [[nodiscard]] std::optional<float> focusOnBoundsOrthographic(const glm::vec3& bounds_min,
                                                                     const glm::vec3& bounds_max,
                                                                     const glm::ivec2& panel_size,
                                                                     const float padding = 1.2f) {
            static constexpr float MIN_BOUNDS_DIAGONAL = 0.001f;
            static constexpr float MIN_PROJECTED_EXTENT = 1.0e-6f;

            const glm::vec3 center = (bounds_min + bounds_max) * 0.5f;
            const float diagonal = glm::length(bounds_max - bounds_min);
            if (!finiteVector(center) || !std::isfinite(diagonal) || diagonal < MIN_BOUNDS_DIAGONAL ||
                panel_size.x <= 0 || panel_size.y <= 0 || !(padding > 0.0f))
                return std::nullopt;

            const glm::vec3 right = R[0];
            const glm::vec3 up = R[1];
            glm::vec2 projected_min(std::numeric_limits<float>::max());
            glm::vec2 projected_max(std::numeric_limits<float>::lowest());
            for (int corner = 0; corner < 8; ++corner) {
                const glm::vec3 point{(corner & 1) ? bounds_max.x : bounds_min.x,
                                      (corner & 2) ? bounds_max.y : bounds_min.y,
                                      (corner & 4) ? bounds_max.z : bounds_min.z};
                const glm::vec2 projected(glm::dot(point - center, right), glm::dot(point - center, up));
                projected_min = glm::min(projected_min, projected);
                projected_max = glm::max(projected_max, projected);
            }
            const glm::vec2 extent = glm::max(projected_max - projected_min, glm::vec2(MIN_PROJECTED_EXTENT));
            const float scale = std::min(static_cast<float>(panel_size.x) / (extent.x * padding),
                                         static_cast<float>(panel_size.y) / (extent.y * padding));
            if (!lfs::rendering::isValidOrthoScale(scale))
                return std::nullopt;

            // The bounding sphere stays in front of the eye plane at any orbit angle.
            t = center + lfs::rendering::cameraBackward(R) * (diagonal * 0.5f * padding + lfs::rendering::DEFAULT_NEAR_PLANE);
            pivot = center;
            clearTransientMotion();
            return scale;
        }

        // Trimmed radius caps analog pan only. Zero clears the cap.
        void setSceneExtent(float radius) {
            if (std::isfinite(radius) && radius >= 0.0f)
                scene_extent_ = radius;
        }

        void rotate(const glm::vec2& pos, bool enforceUpright = false) {
            const glm::vec2 delta = pos - prePos;
            applyLookRotation(-delta.x * rotateSpeed, -delta.y * rotateSpeed, enforceUpright);
            prePos = pos;
        }

        void rotateFpv(const glm::vec2& pos) {
            float distance_to_pivot = glm::length(pivot - t);
            if (!std::isfinite(distance_to_pivot) || distance_to_pivot < 0.1f)
                distance_to_pivot = 5.0f;

            rotate(pos, true);
            updatePivotFromCamera(distance_to_pivot);
        }

        void rotate_roll(float diff) {
            const float ang_rad = diff * rotateRollSpeed;
            R = R * glm::mat3(glm::rotate(glm::mat4(1.0f), ang_rad, glm::vec3(0.0f, 0.0f, 1.0f)));
            // Free-orbit leveling targets this angle instead of zero so a
            // deliberate roll survives subsequent orbiting.
            roll_target = wrapAngle(roll_target + ang_rad);
        }

        void translate(const glm::vec2& pos) { applyPanDrag(pos); }

        // Continuous inputs use rates, independent of pixels and pointer state.
        // Positive angles use the same yaw/pitch convention as orbit rotation.
        void advanceLook(float delta_time, glm::vec2 radians_per_second, bool enforce_upright = true) {
            const auto angles = angularStep(delta_time, radians_per_second);
            if (angles == glm::vec2(0))
                return;
            float distance = glm::length(pivot - t);
            if (!std::isfinite(distance) || distance < 0.1f)
                distance = 5.0f;
            applyLookRotation(angles.x, angles.y, enforce_upright);
            updatePivotFromCamera(distance);
        }

        void advanceOrbit(float delta_time, glm::vec2 radians_per_second, bool trackball = false) {
            const auto angles = angularStep(delta_time, radians_per_second);
            if (angles != glm::vec2(0))
                applyOrbitRotation(angles.x, angles.y, trackball);
        }

        // Pan rate is a fraction of the working distance per second, right/up.
        // The scene radius caps analog velocity independently of pointer drags.
        void advancePan(float delta_time, glm::vec2 relative_velocity) {
            if (!validRateStep(delta_time, relative_velocity))
                return;
            const float distance = panDistance();
            const auto movement = (R[0] * relative_velocity.x + R[1] * relative_velocity.y) * distance * delta_time;
            if (finiteVector(t + movement) && finiteVector(pivot + movement)) {
                t += movement;
                pivot += movement;
            }
        }

        // Signed depth of the pivot along the view axis. Orthographic framing is defined by
        // this depth, not by the Euclidean distance: a pivot off the view axis is farther
        // from the eye than the plane it lies in.
        [[nodiscard]] float pivotViewDepth() const {
            return glm::dot(lfs::rendering::cameraForward(R), pivot - t);
        }

        // Moves the eye along the view axis until the pivot plane is at view_depth. An
        // orthographic image does not change; a perspective one shows the pivot plane at
        // the matching size.
        void setPivotViewDepth(const float view_depth) {
            if (!std::isfinite(view_depth) || view_depth <= 0.0f)
                return;
            const float current = pivotViewDepth();
            if (!std::isfinite(current))
                return;
            const glm::vec3 position = t + lfs::rendering::cameraForward(R) * (current - view_depth);
            if (finiteVector(position))
                t = position;
        }

        // Orthographic pan. The projected size of the scene does not depend on the pivot
        // distance, so the step is given directly in world units per second along
        // right/up (the caller derives it from the visible world extent).
        void advanceOrthographicPan(float delta_time, glm::vec2 world_velocity) {
            if (!validRateStep(delta_time, world_velocity))
                return;
            const auto movement = (R[0] * world_velocity.x + R[1] * world_velocity.y) * delta_time;
            if (finiteVector(t + movement) && finiteVector(pivot + movement)) {
                t += movement;
                pivot += movement;
            }
        }

        // Orbit/trackball dolly follows the camera-to-pivot ray. A positive rate
        // approaches the pivot exponentially; limits never move an already
        // out-of-range camera farther out or snap it back into the range.
        void advanceDolly(float delta_time, float relative_rate) {
            if (!validRateStep(delta_time, {relative_rate, 0}) || relative_rate == 0)
                return;
            const auto offset = pivot - t;
            const float distance = glm::length(offset);
            if (!std::isfinite(distance) || distance <= 0)
                return;
            const double minimum = std::min(distance, 0.1f);
            const double maximum = std::max(distance, lfs::rendering::DEFAULT_FAR_PLANE);
            const double exponent = std::clamp(-double(relative_rate) * delta_time,
                                               std::log(minimum / distance), std::log(maximum / distance));
            const float next = static_cast<float>(distance * std::exp(exponent));
            const auto position = pivot - (offset / distance) * next;
            if (finiteVector(position))
                t = position;
        }

        // Orthographic dolly changes projection scale only. The caller applies
        // the returned scale to the addressed viewport/render settings.
        [[nodiscard]] float advanceOrthographicDolly(float delta_time, float relative_rate, float scale) const {
            if (!validRateStep(delta_time, {relative_rate, 0}) || !std::isfinite(scale) || scale <= 0 || relative_rate == 0)
                return scale;
            const double minimum = std::min(scale, lfs::rendering::MIN_ORTHO_SCALE);
            const double maximum = std::max(scale, lfs::rendering::MAX_ORTHO_SCALE);
            const double exponent = std::clamp(double(relative_rate) * delta_time,
                                               std::log(minimum / scale), std::log(maximum / scale));
            return static_cast<float>(scale * std::exp(exponent));
        }

        // Orthographic wheel zoom. One scroll unit at the default zoom speed magnifies by
        // kOrthoZoomStep; the level scales the exponent, so a step in and the same step
        // out return to the start at every speed.
        static constexpr float kDefaultZoomSpeed = 11.0f;
        static constexpr float kOrthoZoomStep = 1.1f;
        [[nodiscard]] float zoomOrthographic(const float delta, const float scale) const {
            return advanceOrthographicDolly(
                1.0f, delta * (zoomSpeed / kDefaultZoomSpeed) * std::log(kOrthoZoomStep), scale);
        }

        // Orthographic wheel zoom anchored on a world point under the cursor: scales the
        // orthographic zoom and shifts eye + pivot laterally in the view plane so `anchor`
        // stays projected onto the same screen pixel.
        [[nodiscard]] float zoomOrthographicTowardPoint(const float delta,
                                                        const float current_scale,
                                                        const glm::vec3& anchor) {
            const float next_scale = zoomOrthographic(delta, current_scale);
            if (!lfs::rendering::isValidOrthoScale(current_scale) ||
                !lfs::rendering::isValidOrthoScale(next_scale) ||
                next_scale == current_scale || !finiteVector(anchor)) {
                return next_scale;
            }
            const glm::vec3 to_anchor = anchor - t;
            const glm::vec3 lateral_offset =
                R[0] * glm::dot(to_anchor, R[0]) + R[1] * glm::dot(to_anchor, R[1]);
            const glm::vec3 shift = lateral_offset * (1.0f - current_scale / next_scale);
            if (finiteVector(t + shift) && finiteVector(pivot + shift)) {
                t += shift;
                pivot += shift;
            }
            return next_scale;
        }

        // Perspective wheel zoom anchored on a world point under the cursor: translates the
        // eye along the ray normalize(anchor - t) so `anchor` stays pinned at the exact same
        // screen pixel, respecting projected camera-space depth against the active clipping planes.
        void zoomTowardPoint(const float delta,
                             const glm::vec3& anchor,
                             const bool carry_pivot = false,
                             const float near_plane = lfs::rendering::DEFAULT_NEAR_PLANE,
                             const float far_plane = lfs::rendering::DEFAULT_FAR_PLANE) {
            if (!std::isfinite(delta) || !finiteVector(anchor)) {
                zoom(delta, carry_pivot);
                return;
            }
            const glm::vec3 forward = lfs::rendering::cameraForward(R);
            const glm::vec3 to_anchor = anchor - t;
            const float dist_to_anchor = glm::length(to_anchor);
            const float anchor_depth = glm::dot(to_anchor, forward);
            if (!std::isfinite(dist_to_anchor) || dist_to_anchor <= 1e-5f ||
                !std::isfinite(anchor_depth) || anchor_depth <= 1e-4f) {
                zoom(delta, carry_pivot);
                return;
            }

            constexpr float kZoomFractionPerLevel = 0.01f;
            const float effective_near = (std::isfinite(near_plane) && near_plane > 0.0f)
                                             ? near_plane
                                             : lfs::rendering::DEFAULT_NEAR_PLANE;
            const float effective_far = std::max(
                lfs::rendering::effectiveFarPlane(far_plane), effective_near);
            // Keep min_depth strictly inside [effective_near, effective_far] so tight valid
            // near/far pairs (e.g. 0.1 / 0.102) never push the outward clamp past effective_far.
            const float safe_near = std::min(
                std::max(effective_near * 1.05f, 1e-3f),
                effective_near + 0.5f * (effective_far - effective_near));
            const float min_depth = std::min(safe_near, effective_far);
            const glm::vec3 dir = to_anchor / dist_to_anchor;
            const float dir_forward = anchor_depth / dist_to_anchor;
            const float adaptive_speed = zoomSpeed * kZoomFractionPerLevel * dist_to_anchor;
            float distance = delta * adaptive_speed;

            if (delta > 0.0f) {
                // Clamp inward motion by projected camera-space depth so off-axis anchors
                // never cross the active near clipping plane.
                const float max_inward = std::max(0.0f, (anchor_depth - min_depth) / dir_forward);
                distance = std::min(distance, max_inward);
            } else if (delta < 0.0f && !carry_pivot) {
                // Clamp outward motion strictly by projected camera-space depth against the
                // active far clipping plane (not radial distance).
                const float pivot_depth = std::max(0.0f, glm::dot(pivot - t, forward));
                const float max_depth_now = std::max(anchor_depth, pivot_depth);
                const float max_outward_depth =
                    std::max(0.0f, (effective_far - max_depth_now) / dir_forward);
                distance = std::max(distance, -max_outward_depth);
            }

            const glm::vec3 movement = distance * dir;
            if (!finiteVector(t + movement))
                return;

            t += movement;
            if (carry_pivot) {
                if (finiteVector(pivot + movement))
                    pivot += movement;
                return;
            }

            // Shift pivot laterally with the eye so orbit distance tracks view depth without
            // sliding the pivot off-axis; preserve forward depth and clamp behind-camera pivot.
            const glm::vec3 lateral = movement - forward * glm::dot(movement, forward);
            if (finiteVector(pivot + lateral))
                pivot += lateral;
            if (delta > 0.0f && glm::dot(pivot - t, forward) < min_depth) {
                pivot = t + forward * min_depth;
            }
        }

        void zoom(float delta, bool carry_pivot = false) {
            // zoomSpeed is a 0..100 level (default 11) mapped linearly to the
            // fraction of the camera-to-pivot distance covered per scroll unit;
            // level 100 matches the previous fastest setting (full distance).
            dolly(lfs::vis::input::wheelZoomFraction(delta, zoomSpeed), carry_pivot);
        }

        void zoomToward(const glm::vec3& anchor, float delta, bool carry_pivot = false) {
            dollyToward(anchor, lfs::vis::input::wheelZoomFraction(delta, zoomSpeed), carry_pivot);
        }

        // Moves toward the pivot by `fraction` of the camera-to-pivot distance;
        // a negative fraction moves away.
        void dolly(float fraction, bool carry_pivot = false) {
            const glm::vec3 forward = lfs::rendering::cameraForward(R);
            const float distToPivot = glm::length(pivot - t);
            float distance = fraction * distToPivot;
            if (fraction < 0.0f && !carry_pivot) {
                constexpr float kMaxDistance = lfs::rendering::DEFAULT_FAR_PLANE;
                distance = std::max(distance, -std::max(0.0f, kMaxDistance - distToPivot));
            }
            const glm::vec3 movement = distance * forward;

            t += movement;
            if (carry_pivot) {
                pivot += movement;
                return;
            }

            // Zooming in must never deadlock at the pivot: once the camera
            // reaches the minimum distance, push the pivot ahead instead of
            // stopping. This also recovers a pivot that ended up behind the
            // camera.
            constexpr float kMinDistance = 0.1f;
            if (fraction > 0.0f && glm::dot(pivot - t, forward) < kMinDistance) {
                pivot = t + forward * kMinDistance;
            }
        }

        // Moves toward a world-space anchor (the surface under the cursor) by
        // `fraction` of the camera-to-anchor distance. Camera and pivot scale
        // about the anchor, so it stays fixed on screen while the orbit
        // distance shrinks by the same fraction as a centered dolly.
        void dollyToward(const glm::vec3& anchor, float fraction, bool carry_pivot = false) {
            // Never step onto or past the anchor; close to it, fall back to the
            // centered dolly so zooming in can still push through the surface.
            // "Close" scales with the scene: camera and pivot shrink toward the
            // anchor together, so a fraction of the pivot distance never changes
            // while zooming in and cannot serve as the threshold.
            constexpr float kMaxAnchorFraction = 0.9f;
            constexpr float kMinDistanceSceneFraction = 1.0e-3f;
            constexpr float kMinDistanceUnknownScene = 0.1f;
            const float min_distance = scene_extent_ > 0.0f ? kMinDistanceSceneFraction * scene_extent_
                                                            : kMinDistanceUnknownScene;
            // Measured along the view direction and applied in both directions:
            // once the camera has passed an anchor (cached for the rest of a
            // gesture), moving toward or away from it would reverse the zoom.
            const float ahead = glm::dot(anchor - t, lfs::rendering::cameraForward(R));
            if (ahead < min_distance) {
                dolly(fraction, carry_pivot);
                return;
            }
            fraction = std::min(fraction, kMaxAnchorFraction);
            if (fraction < 0.0f) {
                // Zooming out multiplies the distances by 1 - fraction; keep them
                // within the far plane like dolly() does, so a long scroll-out
                // stays bounded and can zoom back in. A carried pivot keeps its
                // offset, so only the anchor distance grows then.
                constexpr float kMaxDistance = lfs::rendering::DEFAULT_FAR_PLANE;
                const float anchor_distance = glm::length(anchor - t);
                const float distance = carry_pivot ? anchor_distance
                                                   : std::max(anchor_distance, glm::length(pivot - t));
                if (distance > 0.0f)
                    fraction = std::max(fraction, 1.0f - std::max(kMaxDistance, distance) / distance);
            }

            const glm::vec3 movement = fraction * (anchor - t);
            t += movement;
            if (carry_pivot) {
                pivot += movement;
                return;
            }
            pivot += fraction * (anchor - pivot);
        }

        // Walk uses the navigation plane, regardless of look pitch. Only trim
        // excessive length: a partially deflected stick must remain slower.
        [[nodiscard]] glm::vec3 walkVelocity(const lfs::vis::input::NavigationMovement& input,
                                             float speed) const {
            const auto up = navigationUp();
            auto forward = -R[2];
            forward -= up * glm::dot(forward, up);
            if (glm::length(forward) < 1e-5f)
                forward = glm::cross(up, R[0]);
            forward = glm::normalize(forward);
            const auto right = glm::normalize(glm::cross(forward, up));
            const auto direction = forward * input.forward() + right * input.right();
            const float amount = std::min(glm::length(glm::vec2(input.right(), input.forward())), 1.0f);
            return amount > 0.0f ? glm::normalize(direction) * (amount * speed) : glm::vec3(0);
        }

        // WASD movement carried by an exponentially-damped velocity: holding a
        // key eases the camera up to wasdSpeed, releasing lets it glide to rest
        // instead of stopping dead, giving a light sense of inertia. Call every
        // frame while hasWasdMomentum() so a released key can decay to zero.
        void advanceWasd(float deltaTime, bool forward, bool backward, bool left,
                         bool right, bool up, bool down, float additional_speed = 0.0f) {
            advanceWasd(deltaTime, lfs::vis::input::NavigationMovement::fromKeys(forward, backward, left, right, up, down),
                        additional_speed);
        }

        void advanceWasd(float deltaTime, const lfs::vis::input::NavigationMovement& input,
                         float additional_speed = 0.0f) {
            glm::vec3 dir(0.0f);
            if (input.forward() != 0.0f) {
                const glm::vec3 f = lfs::rendering::cameraForward(R);
                dir += f * input.forward();
            }
            if (input.right() != 0.0f) {
                const glm::vec3 r = glm::normalize(R * glm::vec3(1, 0, 0));
                dir += r * input.right();
            }
            if (input.up() != 0.0f) {
                const glm::vec3 u = glm::normalize(R * glm::vec3(0, 1, 0));
                dir += u * input.up();
            }

            const bool held = input.held();
            if (held)
                wasd_hold_seconds_ += deltaTime;
            const float effective_speed = (wasdSpeed + additional_speed) * unitsPerSecondPerLevel();
            const glm::vec3 target_velocity = dir * effective_speed;
            const float blend = 1.0f - std::exp(-deltaTime * kWasdInertiaRate);
            wasd_velocity = glm::mix(wasd_velocity, target_velocity, blend);

            const float stop_speed = kWasdStopFraction * effective_speed;
            if (glm::length2(dir) < 1e-8f && glm::length2(wasd_velocity) < stop_speed * stop_speed) {
                wasd_velocity = glm::vec3(0.0f);
                if (!held)
                    wasd_hold_seconds_ = 0.0f;
                return;
            }

            const glm::vec3 movement = wasd_velocity * deltaTime;
            t += movement;
            pivot += movement;
        }

        float advanceOrthographicWasd(float deltaTime, bool forward, bool backward, bool left,
                                      bool right, bool up, bool down, float ortho_scale,
                                      float equivalent_distance, float additional_speed = 0.0f) {
            return advanceOrthographicWasd(
                deltaTime, lfs::vis::input::NavigationMovement::fromKeys(forward, backward, left, right, up, down),
                ortho_scale, equivalent_distance, additional_speed);
        }

        // Orthographic keyboard/stick navigation. Sliding the eye along the view axis does
        // not change a parallel projection, so forward/backward drives the exponential
        // scale dolly and returns the new scale, while right/up translate in world space.
        // Neither depends on the pivot distance: equivalent_distance is the distance at
        // which a perspective camera shows the current framing, and the dolly rate is the
        // forward speed relative to it.
        float advanceOrthographicWasd(float deltaTime, const lfs::vis::input::NavigationMovement& input,
                                      float ortho_scale, float equivalent_distance,
                                      float additional_speed = 0.0f) {
            const glm::vec3 f = lfs::rendering::cameraForward(R);
            const glm::vec3 r = glm::normalize(R * glm::vec3(1, 0, 0));
            const glm::vec3 u = glm::normalize(R * glm::vec3(0, 1, 0));
            const float forward_input = input.forward();
            const float side_input = input.right();
            const float vertical_input = input.up();
            const bool held = forward_input != 0.0f || side_input != 0.0f || vertical_input != 0.0f;
            if (held)
                wasd_hold_seconds_ += deltaTime;

            const float effective_speed = (wasdSpeed + additional_speed) * unitsPerSecondPerLevel();
            const glm::vec3 lateral_direction = r * side_input + u * vertical_input;
            // The forward component carries the dolly speed through the same inertia.
            const glm::vec3 target_velocity = (f * forward_input + lateral_direction) * effective_speed;
            const float blend = 1.0f - std::exp(-deltaTime * kWasdInertiaRate);
            wasd_velocity = glm::mix(wasd_velocity, target_velocity, blend);

            const float stop_speed = kWasdStopFraction * effective_speed;
            if (glm::length2(target_velocity) < 1e-8f && glm::length2(wasd_velocity) < stop_speed * stop_speed) {
                wasd_velocity = glm::vec3(0.0f);
                if (!held)
                    wasd_hold_seconds_ = 0.0f;
                return ortho_scale;
            }

            const float forward_speed = glm::dot(wasd_velocity, f);
            const float next_scale =
                std::isfinite(equivalent_distance) && equivalent_distance > 1e-6f
                    ? advanceOrthographicDolly(deltaTime, forward_speed / equivalent_distance, ortho_scale)
                    : ortho_scale;
            const glm::vec3 lateral_movement = (wasd_velocity - f * forward_speed) * deltaTime;
            if (finiteVector(t + lateral_movement) && finiteVector(pivot + lateral_movement)) {
                t += lateral_movement;
                pivot += lateral_movement;
            }
            return next_scale;
        }

        [[nodiscard]] bool hasWasdMomentum() const { return glm::length2(wasd_velocity) > 0.0f; }
        void clearWasdMomentum() {
            wasd_velocity = glm::vec3(0.0f);
            wasd_hold_seconds_ = 0.0f;
        }

        // DJI-style stabilized drone flight. Horizontal velocity lives in the
        // world yaw plane so the gimbal pitch never bleeds into the flight
        // direction, and tilt/bank is a bounded visual overlay recomposed from
        // scratch every frame, so roll can never accumulate into R. Call every
        // frame while hasDroneMotion() so braking, leveling and look smoothing
        // settle to rest.
        void advanceDrone(float deltaTime, bool forward, bool backward, bool left,
                          bool right, bool up, bool down, float additional_speed = 0.0f) {
            advanceDrone(deltaTime, lfs::vis::input::NavigationMovement::fromKeys(forward, backward, left, right, up, down),
                         additional_speed);
        }

        void advanceDrone(float deltaTime, const lfs::vis::input::NavigationMovement& input,
                          float additional_speed = 0.0f) {
            syncDroneIfStale();

            const bool sport = additional_speed > 0.0f;
            const bool held = input.held();
            if (held)
                wasd_hold_seconds_ += deltaTime;
            const float max_speed = (wasdSpeed + additional_speed) * unitsPerSecondPerLevel();
            const float max_climb = max_speed * kDroneClimbSpeedFraction;

            const float look_blend = 1.0f - std::exp(-deltaTime * kDroneLookRate);
            const float yaw_err = wrapAngle(drone_yaw_target - drone_yaw);
            const float yaw_applied = yaw_err * look_blend;
            drone_yaw = wrapAngle(drone_yaw + yaw_applied);
            drone_yaw_target = drone_yaw + yaw_err - yaw_applied;
            drone_pitch += (drone_pitch_target - drone_pitch) * look_blend;
            if (std::abs(drone_yaw_target - drone_yaw) < kDroneLookRestRad)
                drone_yaw_target = drone_yaw;
            if (std::abs(drone_pitch_target - drone_pitch) < kDroneLookRestRad)
                drone_pitch_target = drone_pitch;

            const float sin_yaw = std::sin(drone_yaw);
            const float cos_yaw = std::cos(drone_yaw);
            const glm::vec3 fwd_h = navigationVector(glm::vec3(-sin_yaw, 0.0f, -cos_yaw));
            const glm::vec3 right_h = navigationVector(glm::vec3(cos_yaw, 0.0f, -sin_yaw));

            glm::vec3 dir_h(0.0f);
            if (input.forward() != 0.0f)
                dir_h += fwd_h * input.forward();
            if (input.right() != 0.0f)
                dir_h += right_h * input.right();
            const float dir_len2 = glm::length2(dir_h);
            if (dir_len2 > 1.0f)
                dir_h /= std::sqrt(dir_len2);
            const bool has_h_input = dir_len2 > 0.0f;
            const bool has_v_input = input.up() != 0.0f;

            const glm::vec3 target_h = dir_h * max_speed;
            const float target_v = input.up() * max_climb;

            // Real drones brake noticeably harder than they spool up, so the
            // release rate is steeper than the acceleration rate.
            const float accel_scale = sport ? kDroneSportAccelFactor : 1.0f;
            const float rate_h = has_h_input ? kDroneAccelRate * accel_scale : kDroneBrakeRate;
            const float rate_v = has_v_input ? kDroneVerticalAccelRate * accel_scale : kDroneVerticalBrakeRate;
            const glm::vec3 prev_vel_h = drone_vel_h;
            const float prev_vel_v = drone_vel_v;
            const float decay_h = std::exp(-deltaTime * rate_h);
            const float decay_v = std::exp(-deltaTime * rate_v);
            glm::vec3 movement_h = target_h * deltaTime + (prev_vel_h - target_h) * ((1.0f - decay_h) / rate_h);
            float movement_v = target_v * deltaTime + (prev_vel_v - target_v) * ((1.0f - decay_v) / rate_v);
            drone_vel_h = target_h + (prev_vel_h - target_h) * decay_h;
            drone_vel_v = target_v + (prev_vel_v - target_v) * decay_v;

            const float stop_speed = kDroneStopSpeedFraction * max_speed;
            if (!has_h_input && glm::length2(drone_vel_h) < stop_speed * stop_speed) {
                drone_vel_h = glm::vec3(0.0f);
                movement_h = glm::vec3(0.0f);
            }
            if (!has_v_input && std::abs(drone_vel_v) < stop_speed) {
                drone_vel_v = 0.0f;
                movement_v = 0.0f;
            }
            if (!held && glm::length2(drone_vel_h) == 0.0f && drone_vel_v == 0.0f)
                wasd_hold_seconds_ = 0.0f;

            float pivot_distance = glm::length(pivot - t);
            if (!std::isfinite(pivot_distance) || pivot_distance < 0.1f)
                pivot_distance = 5.0f;

            const glm::vec3 movement = movement_h + navigationUp() * movement_v;
            t += movement;

            // Tilt tracks the velocity error (proportional to acceleration for
            // an exponential approach): lean into acceleration, flare back
            // while braking, level at cruise and at hover. Yawing while
            // carrying forward speed adds a coordinated-turn bank on top.
            const float max_pitch_tilt = sport ? kDroneSportMaxPitchTiltRad : kDroneMaxPitchTiltRad;
            const float max_roll_tilt = sport ? kDroneSportMaxRollTiltRad : kDroneMaxRollTiltRad;
            const glm::vec3 accel_err = target_h - drone_vel_h;
            const float yaw_rate = yaw_applied / std::max(deltaTime, 1e-4f);
            const float fwd_speed_frac = glm::clamp(glm::dot(drone_vel_h, fwd_h) / max_speed, 0.0f, 1.0f);
            const float yaw_bank = glm::clamp(yaw_rate / kDroneYawBankRefRate, -1.0f, 1.0f) * fwd_speed_frac;
            const float tilt_pitch_target =
                -max_pitch_tilt * glm::clamp(glm::dot(accel_err, fwd_h) / max_speed, -1.0f, 1.0f);
            const float tilt_roll_target = glm::clamp(
                -max_roll_tilt * glm::clamp(glm::dot(accel_err, right_h) / max_speed, -1.0f, 1.0f) +
                    max_roll_tilt * yaw_bank,
                -max_roll_tilt, max_roll_tilt);
            const float tilt_blend = 1.0f - std::exp(-deltaTime * kDroneTiltRate);
            drone_tilt_pitch += (tilt_pitch_target - drone_tilt_pitch) * tilt_blend;
            drone_tilt_roll += (tilt_roll_target - drone_tilt_roll) * tilt_blend;
            if (std::abs(tilt_pitch_target) < kDroneTiltRestRad && std::abs(drone_tilt_pitch) < kDroneTiltRestRad)
                drone_tilt_pitch = 0.0f;
            if (std::abs(tilt_roll_target) < kDroneTiltRestRad && std::abs(drone_tilt_roll) < kDroneTiltRestRad)
                drone_tilt_roll = 0.0f;

            composeDroneRotation();
            pivot = t + lfs::rendering::cameraForward(R) * pivot_distance;
        }

        // Mouse-look for drone mode: only nudges the yaw / gimbal-pitch
        // targets; the next advanceDrone tick eases the camera toward them.
        void droneLook(const glm::vec2& pos) {
            syncDroneIfStale();
            const glm::vec2 delta = pos - prePos;
            prePos = pos;
            drone_yaw_target -= delta.x * rotateSpeed;
            drone_pitch_target = glm::clamp(drone_pitch_target - delta.y * rotateSpeed,
                                            -kDroneMaxGimbalPitchRad, kDroneMaxGimbalPitchRad);
        }

        void advanceDroneLook(float delta_time, glm::vec2 radians_per_second) {
            const auto angles = angularStep(delta_time, radians_per_second);
            if (angles == glm::vec2(0))
                return;
            syncDroneIfStale();
            // Bound the target before advanceDrone's angle wrapping loop.
            drone_yaw_target = static_cast<float>(std::remainder(
                double(drone_yaw_target) + angles.x, double(glm::two_pi<float>())));
            drone_pitch_target = static_cast<float>(std::clamp(
                double(drone_pitch_target) + angles.y,
                -double(kDroneMaxGimbalPitchRad), double(kDroneMaxGimbalPitchRad)));
        }

        // Snaps any pre-existing roll level on entry (precedent: FPV rebuilds
        // an upright frame on the first look drag).
        void enterDrone() {
            clearWasdMomentum();
            syncDroneFromR();
            composeDroneRotation();
            resetRollTarget();
        }

        // Levels the horizon (keeping the gimbal pitch) unless something else
        // rotated the camera since the drone last wrote R.
        void finishDrone() {
            if (drone_synced && R == drone_last_R) {
                drone_tilt_pitch = 0.0f;
                drone_tilt_roll = 0.0f;
                composeDroneRotation();
                resetRollTarget();
            }
            clearDroneMotion();
        }

        // Every term below has a snap-to-rest in advanceDrone, so this provably
        // reaches false once inputs stop.
        [[nodiscard]] bool hasDroneMotion() const {
            return glm::length2(drone_vel_h) > 0.0f || drone_vel_v != 0.0f ||
                   drone_tilt_pitch != 0.0f || drone_tilt_roll != 0.0f ||
                   drone_yaw != drone_yaw_target || drone_pitch != drone_pitch_target;
        }

        void clearDroneMotion() {
            drone_vel_h = glm::vec3(0.0f);
            drone_vel_v = 0.0f;
            wasd_hold_seconds_ = 0.0f;
            drone_tilt_pitch = 0.0f;
            drone_tilt_roll = 0.0f;
            drone_yaw_target = drone_yaw;
            drone_pitch_target = drone_pitch;
            drone_synced = false;
        }

        void initScreenPos(const glm::vec2& pos) { prePos = pos; }

        // Keep a live camera drag anchored on the cursor when another handler
        // consumes the motion, so the next sample is only the new delta.
        void followDragPointer(const glm::vec2& pos, float time) {
            prePos = pos;
            pan_last_time = time;
            orbit_last_time = time;
        }

        void setPivot(const glm::vec3& new_pivot, const bool show_indicator = true) {
            if (pivot.x == new_pivot.x && pivot.y == new_pivot.y &&
                pivot.z == new_pivot.z)
                return;
            pivot = new_pivot;
            if (show_indicator)
                pivot_set_time = std::chrono::steady_clock::now();
        }

        glm::vec3 getPivot() const { return pivot; }

        float getSecondsSincePivotSet() const {
            return std::chrono::duration<float>(
                       std::chrono::steady_clock::now() - pivot_set_time)
                .count();
        }

        void updatePivotFromCamera(float distance = 5.0f) {
            const glm::vec3 forward = lfs::rendering::cameraForward(R);
            pivot = t + forward * distance;
        }

        void startRotateAroundCenter(const glm::vec2& pos, float time) {
            prePos = pos;
            orbit_last_time = time;
            isOrbiting = true;
            clearOrbitMomentum();
        }

        void updateRotateAroundCenter(const glm::vec2& pos, float /*time*/) {
            if (isOrbiting)
                applyOrbitDrag(pos, false);
        }

        void updateTrackballRotateAroundCenter(const glm::vec2& pos, float /*time*/) {
            if (isOrbiting)
                applyOrbitDrag(pos, true);
        }

        // Release intentionally keeps the momentum so updateOrbitCoast can ease
        // the view to a stop rather than halting it dead.
        void endRotateAroundCenter() { isOrbiting = false; }

        // Like updateRotateAroundCenter, but also remembers the recent angular
        // motion so the view can coast on release. The rotation still applies
        // immediately; only the post-release coast is new.
        void orbitDrag(const glm::vec2& pos, bool trackball, float time) {
            if (!isOrbiting)
                return;
            const glm::vec2 rotation = applyOrbitDrag(pos, trackball);
            const float sample_time = std::max(time - orbit_last_time, kOrbitMinSampleTime);
            orbit_last_time = time;
            orbit_coast_trackball = trackball;
            orbit_vel_yaw = glm::mix(orbit_vel_yaw, rotation.x / sample_time, kOrbitVelBlend);
            orbit_vel_pitch = glm::mix(orbit_vel_pitch, rotation.y / sample_time, kOrbitVelBlend);
        }

        // Fade stored motion while the button is still held, so pausing before
        // release lets the coast die down rather than flinging on a stale drag.
        void decayOrbitMomentum(float deltaTime) {
            const float decay = std::exp(-deltaTime * kOrbitCoastRate);
            orbit_vel_yaw *= decay;
            orbit_vel_pitch *= decay;
            snapOrbitMomentumToRest();
        }

        // Coast after release by integrating remembered angular velocity while
        // decaying it to zero.
        void updateOrbitCoast(float deltaTime) {
            if (!hasOrbitMomentum())
                return;
            const float decay = std::exp(-deltaTime * kOrbitCoastRate);
            const float coast_time = (1.0f - decay) / kOrbitCoastRate;
            applyOrbitRotation(
                orbit_vel_yaw * coast_time,
                orbit_vel_pitch * coast_time,
                orbit_coast_trackball);
            orbit_vel_yaw *= decay;
            orbit_vel_pitch *= decay;
            snapOrbitMomentumToRest();
        }

        [[nodiscard]] bool hasOrbitMomentum() const {
            return orbit_vel_yaw != 0.0f || orbit_vel_pitch != 0.0f;
        }

        void clearOrbitMomentum() {
            orbit_vel_yaw = 0.0f;
            orbit_vel_pitch = 0.0f;
        }

        // Panel height and scale are both measured in pointer pixels.
        void setPanProjection(float height, float focal_mm, std::optional<float> ortho_scale = std::nullopt) {
            pan_orthographic_ = ortho_scale && lfs::rendering::isValidOrthoScale(*ortho_scale);
            if (pan_orthographic_) {
                pan_scale_ = 1.0f / *ortho_scale;
                return;
            }
            if (!std::isfinite(focal_mm) || focal_mm <= 0.0f)
                focal_mm = lfs::rendering::DEFAULT_FOCAL_LENGTH_MM;
            // 1 / fy = 2 tan(vertical FOV / 2) / height.
            pan_scale_ = std::isfinite(height) && height > 0.0f
                             ? lfs::rendering::SENSOR_HEIGHT_35MM / (focal_mm * height)
                             : 0.0f;
        }

        void startPan(const glm::vec2& pos, float time, lfs::rendering::DepthSample surface = {}) {
            prePos = pos;
            pan_last_time = time;
            clearPanMomentum();
            // Lock the grabbed plane through a dolly without replacing the orbit pivot.
            pan_anchor_.reset();
            if (surface.hit() && surface.view_depth > 0.0f && surface.view_depth <= lfs::rendering::DEFAULT_FAR_PLANE)
                pan_anchor_ = t + lfs::rendering::cameraForward(R) * surface.view_depth;
        }

        // Applies a world-space pan from the drag delta and remembers the recent
        // motion so the view can coast to rest on release.
        void panDrag(const glm::vec2& pos, float time) {
            const glm::vec3 movement = applyPanDrag(pos);
            const float sample_time = std::max(time - pan_last_time, kPanMinSampleTime);
            pan_last_time = time;
            pan_velocity = glm::mix(pan_velocity, movement / sample_time, kPanVelBlend);
        }

        // Fade stored motion while the button is still held, so pausing before
        // release lets the coast die down rather than flinging on a stale drag.
        void decayPanMomentum(float deltaTime) {
            pan_velocity *= std::exp(-deltaTime * kPanCoastRate);
            snapPanMomentumToRest();
        }

        // Coast after release by integrating remembered velocity while decaying
        // it to zero.
        void updatePanCoast(float deltaTime) {
            if (!hasPanMomentum())
                return;
            const float decay = std::exp(-deltaTime * kPanCoastRate);
            const float coast_time = (1.0f - decay) / kPanCoastRate;
            const glm::vec3 movement = pan_velocity * coast_time;
            t += movement;
            pivot += movement;
            pan_velocity *= decay;
            snapPanMomentumToRest();
        }

        [[nodiscard]] bool hasPanMomentum() const { return glm::length2(pan_velocity) > 0.0f; }
        void clearPanMomentum() { pan_velocity = glm::vec3(0.0f); }

        // Short eased translation toward a target position; orientation and
        // pivot are not touched, so orbiting mid-glide stays consistent.
        void startGlide(const glm::vec3& target) {
            glide_target_t = target;
            glide_time_left = kGlideDuration;
        }

        [[nodiscard]] bool isGliding() const { return glide_time_left > 0.0f; }

        void finishGlide() {
            if (isGliding()) {
                t = glide_target_t;
                glide_time_left = 0.0f;
            }
        }

        void updateGlide(float delta_time) {
            if (!isGliding())
                return;
            glide_time_left = std::max(glide_time_left - delta_time, 0.0f);
            const float blend = 1.0f - std::exp(-delta_time * kGlideRate);
            t = glm::mix(t, glide_target_t, blend);
            if (glide_time_left == 0.0f || glm::length2(glide_target_t - t) < 1e-8f) {
                t = glide_target_t;
                glide_time_left = 0.0f;
            }
        }

        void clearTransientMotion() {
            clearWasdMomentum();
            clearOrbitMomentum();
            clearPanMomentum();
            clearDroneMotion();
            glide_time_left = 0.0f;
        }

        void setAxisAlignedView(int axis, bool negative) {
            float dist_to_pivot = glm::length(pivot - t);
            if (!std::isfinite(dist_to_pivot) || dist_to_pivot < 0.1f)
                dist_to_pivot = 5.0f;

            R = axisViewRotation(axis, negative);
            const glm::vec3 forward = lfs::rendering::cameraForward(R);
            t = pivot - forward * dist_to_pivot;
            resetRollTarget();
            clearTransientMotion();
        }

        [[nodiscard]] bool snapToNearestAxisView(const float max_angle_degrees,
                                                 int* snapped_axis = nullptr,
                                                 bool* snapped_negative = nullptr) {
            const glm::vec3 forward = glm::normalize(lfs::rendering::cameraForward(R));
            if (!std::isfinite(forward.x) || !std::isfinite(forward.y) || !std::isfinite(forward.z)) {
                return false;
            }

            float best_dot = -1.0f;
            int best_axis = -1;
            bool best_negative = false;

            for (int axis = 0; axis < 3; ++axis) {
                for (const bool negative : {false, true}) {
                    const float dot = glm::dot(forward, axisViewForward(axis, negative));
                    if (dot > best_dot) {
                        best_dot = dot;
                        best_axis = axis;
                        best_negative = negative;
                    }
                }
            }

            const float snap_dot = std::cos(glm::radians(max_angle_degrees));
            if (best_axis < 0 || best_dot < snap_dot) {
                return false;
            }

            setAxisAlignedView(best_axis, best_negative);
            if (snapped_axis) {
                *snapped_axis = best_axis;
            }
            if (snapped_negative) {
                *snapped_negative = best_negative;
            }
            return true;
        }

    private:
        [[nodiscard]] static bool finiteVector(glm::vec3 value) {
            return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
        }

        [[nodiscard]] static bool validRateStep(float delta_time, glm::vec2 rate) {
            return std::isfinite(delta_time) && delta_time > 0 &&
                   std::isfinite(rate.x) && std::isfinite(rate.y);
        }

        [[nodiscard]] static glm::vec2 angularStep(float delta_time, glm::vec2 rate) {
            if (!validRateStep(delta_time, rate))
                return glm::vec2(0);
            const auto angles = rate * delta_time;
            return std::isfinite(angles.x) && std::isfinite(angles.y) ? angles : glm::vec2(0);
        }

        void applyLookRotation(float y, float p, bool enforceUpright) {
            glm::vec3 upVec = enforceUpright ? navigationUp() : R[1];
            if (enforceUpright) {
                // Stop short of the poles, where the upright basis degenerates.
                constexpr float MAX_PITCH = glm::radians(89.0f);
                const glm::vec3 fwd = lfs::rendering::cameraForward(R);
                const float current_pitch = std::asin(glm::clamp(glm::dot(fwd, navigationUp()), -1.0f, 1.0f));
                p = glm::clamp(p, -MAX_PITCH - current_pitch, MAX_PITCH - current_pitch);
            }
            glm::mat3 Ry = glm::mat3(glm::rotate(glm::mat4(1.0f), y, upVec));
            glm::mat3 Rp = glm::mat3(glm::rotate(glm::mat4(1.0f), p, R[0]));
            R = Rp * Ry * R;
            if (enforceUpright) {
                const glm::vec3 forward = lfs::rendering::cameraForward(R);
                const glm::vec3 right = normalizedOr(glm::cross(forward, upVec), R[0]);
                const glm::vec3 up = normalizedOr(glm::cross(-forward, right), R[1]);
                R[0] = right;
                R[1] = up;
                R[2] = -forward;
                roll_target = 0.0f;
            }
        }

        lfs::vis::NavigationUpAxis navigation_up_axis_ = lfs::vis::NavigationUpAxis::LegacyY;
        glm::vec3 navigationVector(const glm::vec3& vector) const {
            return navigation_up_axis_ == lfs::vis::NavigationUpAxis::LegacyY ? vector : lfs::vis::navigationFrame(navigation_up_axis_) * vector;
        }
        float roll_target = 0.0f;
        glm::vec3 glide_target_t{0.0f};
        float glide_time_left = 0.0f;
        static constexpr float kGlideDuration = 0.35f;
        static constexpr float kGlideRate = 15.0f;

        glm::vec3 wasd_velocity{0.0f};
        static constexpr float kWasdInertiaRate = 12.0f;
        static constexpr float kWasdStopFraction = 0.02f;

        // Drone mode state. drone_last_R remembers the exact matrix the drone
        // wrote so any external R mutation (gizmo drag, setViewMatrix, axis
        // views, roll) is detected and forces a re-sync instead of fighting it.
        glm::vec3 drone_vel_h{0.0f};
        float drone_vel_v = 0.0f;
        float drone_yaw = 0.0f;
        float drone_pitch = 0.0f;
        float drone_yaw_target = 0.0f;
        float drone_pitch_target = 0.0f;
        float drone_tilt_pitch = 0.0f;
        float drone_tilt_roll = 0.0f;
        glm::mat3 drone_last_R{1.0f};
        bool drone_synced = false;
        static constexpr float kDroneAccelRate = 5.5f;
        static constexpr float kDroneBrakeRate = 7.5f;
        static constexpr float kDroneVerticalAccelRate = 6.0f;
        static constexpr float kDroneVerticalBrakeRate = 8.0f;
        static constexpr float kDroneClimbSpeedFraction = 0.65f;
        static constexpr float kDroneSportAccelFactor = 2.2f;
        static constexpr float kDroneMaxPitchTiltRad = glm::radians(12.0f);
        static constexpr float kDroneSportMaxPitchTiltRad = glm::radians(18.0f);
        static constexpr float kDroneMaxRollTiltRad = glm::radians(25.0f);
        static constexpr float kDroneSportMaxRollTiltRad = glm::radians(35.0f);
        static constexpr float kDroneTiltRate = 10.0f;
        static constexpr float kDroneLookRate = 30.0f;
        static constexpr float kDroneYawBankRefRate = 2.5f;
        static constexpr float kDroneMaxGimbalPitchRad = glm::radians(89.0f);
        static constexpr float kDroneStopSpeedFraction = 0.02f;
        static constexpr float kDroneTiltRestRad = 2e-3f;
        static constexpr float kDroneLookRestRad = 1e-4f;

        void syncDroneIfStale() {
            if (!drone_synced || R != drone_last_R)
                syncDroneFromR();
        }

        // Extracts yaw and gimbal pitch from the camera forward (discarding
        // any roll in R) and zeroes all motion; used on mode entry and
        // whenever another system rotated the camera behind the drone's back.
        void syncDroneFromR() {
            const glm::mat3 local_rotation = navigation_up_axis_ == lfs::vis::NavigationUpAxis::LegacyY ? R : glm::transpose(lfs::vis::navigationFrame(navigation_up_axis_)) * R;
            const glm::vec3 f = lfs::rendering::cameraForward(local_rotation);
            drone_pitch = glm::clamp(std::asin(glm::clamp(f.y, -1.0f, 1.0f)),
                                     -kDroneMaxGimbalPitchRad, kDroneMaxGimbalPitchRad);
            drone_yaw = glm::length(glm::vec2(f.x, f.z)) > 1e-4f
                            ? std::atan2(-f.x, -f.z)
                            : std::atan2(-local_rotation[0].z, local_rotation[0].x);
            drone_yaw_target = drone_yaw;
            drone_pitch_target = drone_pitch;
            drone_vel_h = glm::vec3(0.0f);
            drone_vel_v = 0.0f;
            drone_tilt_pitch = 0.0f;
            drone_tilt_roll = 0.0f;
            drone_synced = true;
        }

        // R = Ry(yaw) * Rx(gimbal + tilt) * Rz(bank). Rebuilt from scratch each
        // frame, so the bank term vanishes exactly when the tilt state is zero
        // and roll can never drift into the persistent orientation. The
        // combined pitch is clamped so an aggressive tilt on top of a steep
        // gimbal can never cross the pole and flip the view.
        void composeDroneRotation() {
            const float pitch_total = glm::clamp(drone_pitch + drone_tilt_pitch,
                                                 -kDroneMaxGimbalPitchRad, kDroneMaxGimbalPitchRad);
            const glm::mat3 Ry = glm::mat3(glm::rotate(glm::mat4(1.0f), drone_yaw, glm::vec3(0.0f, 1.0f, 0.0f)));
            const glm::mat3 Rx = glm::mat3(glm::rotate(glm::mat4(1.0f), pitch_total, glm::vec3(1.0f, 0.0f, 0.0f)));
            const glm::mat3 Rz = glm::mat3(glm::rotate(glm::mat4(1.0f), drone_tilt_roll, glm::vec3(0.0f, 0.0f, 1.0f)));
            R = Ry * Rx * Rz;
            if (navigation_up_axis_ != lfs::vis::NavigationUpAxis::LegacyY)
                R = lfs::vis::navigationFrame(navigation_up_axis_) * R;
            drone_last_R = R;
        }

        // WASD moves the same in every scene: level 10 is one world unit (a
        // metre in metric scenes) per second and level 20 two. Holding movement
        // keys longer than kWasdHoldDelaySeconds speeds it up by
        // kWasdHoldBoostPerSecond times that speed each second, up to
        // kWasdHoldMaxBoost times, so a tap stays precise and a long hold
        // crosses large scenes. Turning or reversing keeps the speed; coming to
        // rest with no key held starts over.
        static constexpr float kWasdUnitsPerSecondPerLevel = 0.1f;
        static constexpr float kWasdHoldDelaySeconds = 0.2f;
        static constexpr float kWasdHoldBoostPerSecond = 6.0f;
        static constexpr float kWasdHoldMaxBoost = 20.0f;
        float wasd_hold_seconds_ = 0.0f;

        float unitsPerSecondPerLevel() const {
            const float boost = 1.0f + kWasdHoldBoostPerSecond * std::max(0.0f, wasd_hold_seconds_ - kWasdHoldDelaySeconds);
            return kWasdUnitsPerSecondPerLevel * std::min(boost, kWasdHoldMaxBoost);
        }

        // Analog pan uses pivot distance when the scene radius is unknown.
        float scene_extent_ = 0.0f;
        // Cap pan distance against the trimmed scene radius. A minimum tied to
        // scene size makes large scenes pan too fast when the camera/pivot is
        // still close to the origin.
        static constexpr float kPanMaxDistanceFraction = 1.0f;

        float orbit_vel_yaw = 0.0f;
        float orbit_vel_pitch = 0.0f;
        float orbit_last_time = 0.0f;
        bool orbit_coast_trackball = false;
        static constexpr float kOrbitMinSampleTime = 1.0f / 240.0f;
        static constexpr float kOrbitVelBlend = 0.35f;
        static constexpr float kOrbitCoastRate = 18.0f;
        static constexpr float kOrbitStopVelocity = 1e-4f;

        void snapOrbitMomentumToRest() {
            if (std::abs(orbit_vel_yaw) < kOrbitStopVelocity &&
                std::abs(orbit_vel_pitch) < kOrbitStopVelocity) {
                orbit_vel_yaw = 0.0f;
                orbit_vel_pitch = 0.0f;
            }
        }

        void applyOrbitRotation(float yaw, float pitch, bool trackball) {
            if (trackball) {
                applyTrackballRotationAroundCenter(yaw, pitch);
            } else {
                applyRotationAroundCenter(yaw, pitch);
            }
        }

        // Maps a drag delta to an orbit rotation, applies it, and returns the
        // applied (yaw, pitch) so callers can track angular momentum.
        glm::vec2 applyOrbitDrag(const glm::vec2& pos, bool trackball) {
            const glm::vec2 delta = pos - prePos;
            const glm::vec2 rotation(-delta.x * rotateCenterSpeed, -delta.y * rotateCenterSpeed);
            prePos = pos;
            applyOrbitRotation(rotation.x, rotation.y, trackball);
            return rotation;
        }

        glm::vec3 pan_velocity{0.0f};
        float pan_last_time = 0.0f;
        std::optional<glm::vec3> pan_anchor_;
        float pan_scale_ = 0.0f;
        bool pan_orthographic_ = false;
        static constexpr float kPanMinSampleTime = 1.0f / 240.0f;
        static constexpr float kPanVelBlend = 0.35f;
        static constexpr float kPanCoastRate = 18.0f;
        static constexpr float kPanStopVelocity = 1e-4f;

        void snapPanMomentumToRest() {
            if (glm::length2(pan_velocity) < kPanStopVelocity * kPanStopVelocity)
                pan_velocity = glm::vec3(0.0f);
        }

        [[nodiscard]] float panDistance() const {
            const float distance = glm::length(pivot - t);
            return scene_extent_ > 0.0f ? std::min(distance, scene_extent_ * kPanMaxDistanceFraction) : distance;
        }

        // Maps a drag delta to a world-space translation, applies it to camera
        // and pivot, advances prePos, and returns the applied movement so
        // callers can track momentum.
        glm::vec3 applyPanDrag(const glm::vec2& pos) {
            const glm::vec2 delta = pos - prePos;
            prePos = pos;
            float world_per_pixel = pan_scale_;
            if (!pan_orthographic_) {
                float depth = pan_anchor_ ? glm::dot(lfs::rendering::cameraForward(R), *pan_anchor_ - t) : pivotViewDepth();
                if (!std::isfinite(depth) || depth <= 0.0f)
                    depth = 5.0f;
                world_per_pixel *= std::min(depth, lfs::rendering::DEFAULT_FAR_PLANE) *
                                   kPerspectivePanGain *
                                   (translateSpeed / kDefaultTranslateSpeed);
            }
            const glm::vec3 movement = (-delta.x * R[0] + delta.y * R[1]) * world_per_pixel;
            if (!finiteVector(t + movement) || !finiteVector(pivot + movement))
                return glm::vec3(0.0f);
            t += movement;
            pivot += movement;
            return movement;
        }

        [[nodiscard]] static float wrapAngle(float angle) {
            while (angle > glm::pi<float>())
                angle -= glm::two_pi<float>();
            while (angle < -glm::pi<float>())
                angle += glm::two_pi<float>();
            return angle;
        }

        [[nodiscard]] static glm::vec3 axisViewForward(const int axis, const bool negative) {
            const float sign = negative ? -1.0f : 1.0f;
            switch (axis) {
            case 0: return glm::vec3(-sign, 0.0f, 0.0f);
            case 1: return glm::vec3(0.0f, -sign, 0.0f);
            case 2: return glm::vec3(0.0f, 0.0f, -sign);
            default: return glm::vec3(0.0f, 0.0f, -1.0f);
            }
        }

        [[nodiscard]] glm::vec3 axisViewUp(const int axis, const bool negative) const {
            if (navigation_up_axis_ != lfs::vis::NavigationUpAxis::LegacyY) {
                const auto forward = axisViewForward(axis, negative);
                const auto up = navigationUp();
                return std::abs(glm::dot(forward, up)) < 0.99f ? up : navigationVector(glm::vec3(0, 0, -glm::dot(forward, up)));
            }
            const float sign = negative ? -1.0f : 1.0f;
            switch (axis) {
            case 0: return glm::vec3(0.0f, 1.0f, 0.0f);
            case 1: return glm::vec3(0.0f, 0.0f, sign);
            case 2: return glm::vec3(0.0f, 1.0f, 0.0f);
            default: return glm::vec3(0.0f, 1.0f, 0.0f);
            }
        }

        [[nodiscard]] glm::mat3 axisViewRotation(const int axis, const bool negative) const {
            return lfs::rendering::makeVisualizerLookAtRotation(
                glm::vec3(0.0f),
                axisViewForward(axis, negative),
                axisViewUp(axis, negative));
        }

        [[nodiscard]] static glm::mat3 orthonormalizeRotation(const glm::mat3& rotation) {
            glm::vec3 right = rotation[0];
            glm::vec3 up = rotation[1];

            if (glm::length2(right) < 1e-10f) {
                right = glm::vec3(1.0f, 0.0f, 0.0f);
            }
            right = glm::normalize(right);

            up -= right * glm::dot(up, right);
            if (glm::length2(up) < 1e-10f) {
                const glm::vec3 fallback_forward = glm::normalize(-rotation[2]);
                const glm::vec3 fallback_up =
                    std::abs(fallback_forward.y) < 0.99f ? glm::vec3(0.0f, 1.0f, 0.0f)
                                                         : glm::vec3(1.0f, 0.0f, 0.0f);
                right = glm::normalize(glm::cross(fallback_forward, fallback_up));
                up = glm::normalize(glm::cross(right, fallback_forward));
                return glm::mat3(right, up, -fallback_forward);
            }
            up = glm::normalize(up);

            glm::vec3 back = glm::cross(right, up);
            if (glm::length2(back) < 1e-10f) {
                back = glm::vec3(0.0f, 0.0f, 1.0f);
            } else {
                back = glm::normalize(back);
            }

            return glm::mat3(right, up, back);
        }

        [[nodiscard]] static glm::vec3 normalizedOr(const glm::vec3& value, const glm::vec3& fallback) {
            const float length = glm::length(value);
            if (!std::isfinite(length) || length <= 1e-6f) {
                return fallback;
            }
            return value / length;
        }

        [[nodiscard]] glm::mat3 makeRollStableOrbitRotation(const glm::vec3& eye,
                                                            const glm::vec3& target,
                                                            const glm::vec3& transported_right,
                                                            const glm::mat3& fallback_rotation,
                                                            const float step_angle,
                                                            const float roll_target_angle) const {
            const glm::vec3 WORLD_UP = navigationUp();

            const glm::vec3 view = target - eye;
            const float view_length = glm::length(view);
            if (!std::isfinite(view_length) || view_length <= 1e-6f) {
                return orthonormalizeRotation(fallback_rotation);
            }

            const glm::vec3 forward = view / view_length;

            glm::vec3 right = transported_right - forward * glm::dot(transported_right, forward);
            const float transported_length = glm::length(right);
            if (std::isfinite(transported_length) && transported_length > 1e-4f) {
                right /= transported_length;
            } else {
                const glm::vec3 fallback_up = lfs::rendering::chooseFallbackUp(forward);
                right = normalizedOr(glm::cross(forward, fallback_up), glm::vec3(1.0f, 0.0f, 0.0f));
            }

            // Level out roll gradually, at most as fast as the orbit step itself,
            // so leveling is independent of mouse-event granularity and never
            // snaps. cross(forward, WORLD_UP) is ill-conditioned near the poles
            // (its direction swings arbitrarily fast as forward approaches
            // vertical), so the correction fades to pure parallel transport
            // there.
            glm::vec3 level_right = glm::cross(forward, WORLD_UP);
            const float level_length = glm::length(level_right);
            if (level_length > 1e-4f && std::isfinite(step_angle) && step_angle > 0.0f) {
                level_right /= level_length;
                if (glm::dot(level_right, right) < 0.0f) {
                    level_right = -level_right;
                }
                if (roll_target_angle != 0.0f) {
                    // Rolling the camera by +a rotates its right vector by -a
                    // about forward; aim the leveler at the rolled frame.
                    level_right = level_right * std::cos(roll_target_angle) -
                                  glm::cross(forward, level_right) * std::sin(roll_target_angle);
                }

                const float pole_blend = glm::smoothstep(
                    0.95f, 0.999f, std::abs(glm::dot(forward, WORLD_UP)));
                const float max_correction = step_angle * (1.0f - pole_blend);

                const float cos_err = glm::clamp(glm::dot(right, level_right), -1.0f, 1.0f);
                const float sin_err = glm::clamp(glm::dot(forward, glm::cross(right, level_right)), -1.0f, 1.0f);
                const float roll_error = std::atan2(sin_err, cos_err);
                const float correction = glm::clamp(roll_error, -max_correction, max_correction);

                right = right * std::cos(correction) + glm::cross(forward, right) * std::sin(correction);
                right = normalizedOr(right, level_right);
            }

            const glm::vec3 backward = -forward;
            const glm::vec3 up = normalizedOr(glm::cross(backward, right), glm::vec3(0.0f, 1.0f, 0.0f));
            return glm::mat3(right, up, backward);
        }

        void applyRotationAroundCenter(const float yaw, const float pitch) {
            const glm::vec3 WORLD_UP = navigationUp();
            // Just short of vertical: keeps the upright re-orthogonalization
            // below well-conditioned (right length >= 0.014) while allowing a
            // near-top-down view.
            constexpr float MAX_VERTICAL_DOT = 0.9999f;
            constexpr float HORIZONTAL_COMPONENT = 0.01414178f; // sqrt(1 - 0.9999^2)

            // Saturate the pitch input at the elevation limit. A fast drag
            // event could otherwise step across the pole in one event and the
            // upright rebuild below would flip the view 180 degrees. From an
            // exact axis pole view (|elevation| > limit) the allowed range
            // keeps only the exit direction whose rebuilt right stays aligned
            // with the current frame, so leaving the pole never flips either.
            const float max_elevation = std::asin(MAX_VERTICAL_DOT);
            const glm::vec3 fwd = lfs::rendering::cameraForward(R);
            const float elevation = std::asin(glm::clamp(glm::dot(fwd, navigationUp()), -1.0f, 1.0f));
            const float limit = std::max(max_elevation, std::abs(elevation));
            const float clamped_pitch = glm::clamp(pitch, -limit - elevation, limit - elevation);

            // Apply yaw (world Y) and pitch (local right)
            const glm::mat3 Ry = glm::mat3(glm::rotate(glm::mat4(1.0f), yaw, WORLD_UP));
            const glm::mat3 Rp = glm::mat3(glm::rotate(glm::mat4(1.0f), clamped_pitch, R[0]));
            const glm::mat3 U = Rp * Ry;

            // Transform position and orientation
            const float dist = glm::length(t - pivot);
            t = pivot + U * (t - pivot);
            R = U * R;

            // Clamp forward to prevent gimbal lock
            glm::vec3 forward = lfs::rendering::cameraForward(R);
            const float upDot = glm::dot(forward, WORLD_UP);

            if (std::abs(upDot) > MAX_VERTICAL_DOT) {
                const glm::vec3 horizontal = forward - WORLD_UP * upDot;
                const float horizLen = glm::length(horizontal);

                if (horizLen > 1e-4f) {
                    const float sign = upDot > 0.0f ? 1.0f : -1.0f;
                    forward = (horizontal / horizLen) * HORIZONTAL_COMPONENT + WORLD_UP * (sign * MAX_VERTICAL_DOT);
                    t = pivot - forward * dist;
                }
            }

            // Re-orthogonalize to prevent roll drift
            glm::vec3 right = glm::cross(forward, WORLD_UP);
            const float rightLen = glm::length(right);
            right = (rightLen > 1e-2f) ? right / rightLen
                                       : glm::normalize(R[0] - forward * glm::dot(R[0], forward));

            R[0] = right;
            R[1] = glm::normalize(glm::cross(-forward, right));
            R[2] = -forward;
            resetRollTarget();
        }

        void applyTrackballRotationAroundCenter(const float yaw, const float pitch) {
            const glm::vec3 orbit_offset = t - pivot;
            const float orbit_distance = glm::length(orbit_offset);
            if (!std::isfinite(orbit_distance) || orbit_distance <= 1e-6f) {
                R = orthonormalizeRotation(R);
                return;
            }

            const glm::vec3 local_up = normalizedOr(R[1], glm::vec3(0.0f, 1.0f, 0.0f));
            const glm::vec3 local_right = normalizedOr(R[0], glm::vec3(1.0f, 0.0f, 0.0f));
            const glm::mat3 Ry = glm::mat3(glm::rotate(glm::mat4(1.0f), yaw, local_up));
            const glm::vec3 pitch_axis = normalizedOr(Ry * local_right, local_right);
            const glm::mat3 Rp = glm::mat3(glm::rotate(glm::mat4(1.0f), pitch, pitch_axis));
            const glm::mat3 U = Rp * Ry;

            const glm::vec3 rotated_offset = U * orbit_offset;
            const float rotated_distance = glm::length(rotated_offset);
            if (!std::isfinite(rotated_distance) || rotated_distance <= 1e-6f) {
                R = orthonormalizeRotation(R);
                return;
            }

            t = pivot + (rotated_offset / rotated_distance) * orbit_distance;
            R = makeRollStableOrbitRotation(
                t,
                pivot,
                U * local_right,
                U * R,
                std::abs(yaw) + std::abs(pitch),
                roll_target);
        }
    };

public:
    static constexpr float INVALID_WORLD_POS = -1e10f;

    glm::ivec2 windowSize;
    glm::ivec2 frameBufferSize;
    CameraMotion camera;
    // Zoom of one panel whose view shows two cameras (model alignment). Every
    // other orthographic view takes its scale from its own view settings.
    std::optional<float> ortho_scale_override;

    Viewport(size_t width = 1280, size_t height = 720) {
        windowSize = glm::ivec2(width, height);
        camera = CameraMotion();
        camera.setPanProjection(static_cast<float>(height), lfs::rendering::DEFAULT_FOCAL_LENGTH_MM);
        camera.setZoomSpeed(lfs::vis::UserPreferences::instance().zoomSpeed());
        camera.setWasdSpeed(lfs::vis::UserPreferences::instance().navigationSpeed());
    }

    void setViewMatrix(const glm::mat3& R, const glm::vec3& t) {
        camera.R = R;
        camera.t = t;
        camera.resetRollTarget();
        camera.clearTransientMotion();
    }

    glm::mat3 getRotationMatrix() const {
        return camera.R;
    }

    glm::vec3 getTranslation() const {
        return camera.t;
    }

    glm::mat4 getViewMatrix() const {
        return lfs::rendering::makeViewMatrix(camera.R, camera.t);
    }

    glm::mat4 getProjectionMatrix(float focal_length_mm = lfs::rendering::DEFAULT_FOCAL_LENGTH_MM,
                                  float near_plane = lfs::rendering::DEFAULT_NEAR_PLANE,
                                  float far_plane = lfs::rendering::DEFAULT_FAR_PLANE) const {
        float aspect_ratio = static_cast<float>(windowSize.x) / static_cast<float>(windowSize.y);
        float fov_radians = lfs::rendering::focalLengthToVFovRad(focal_length_mm);
        return glm::perspective(fov_radians, aspect_ratio, near_plane, far_plane);
    }

    // Projection of this viewport as it is drawn. The focal-length overload above is
    // perspective only; an orthographic panel needs its effective scale (viewport pixels
    // per world unit, see effectiveOrthoScale).
    [[nodiscard]] glm::mat4 getProjectionMatrix(const float focal_length_mm,
                                                const bool orthographic,
                                                const float ortho_scale,
                                                const float near_plane = lfs::rendering::DEFAULT_NEAR_PLANE,
                                                const float far_plane = lfs::rendering::DEFAULT_FAR_PLANE) const {
        return lfs::rendering::createProjectionMatrixFromFocal(
            glm::max(windowSize, glm::ivec2(1)), focal_length_mm, orthographic, ortho_scale, near_plane, far_plane);
    }

    // Orthographic zoom of this panel: its own override, else the shared setting.
    [[nodiscard]] float effectiveOrthoScale(const float settings_ortho_scale) const {
        return lfs::rendering::sanitizeOrthoScale(ortho_scale_override.value_or(settings_ortho_scale));
    }

    // Orthographic zoom of this panel for a projection sized to a raster target. The
    // stored zoom counts on-screen pixels per world unit of a view screen_height pixels
    // tall, so a target of another height rescales it and shows the same world extent.
    [[nodiscard]] float rasterOrthoScale(const float settings_ortho_scale,
                                         const int raster_height,
                                         const float screen_height) const {
        return lfs::rendering::orthoScaleForRasterHeight(
            effectiveOrthoScale(settings_ortho_scale), raster_height, static_cast<int>(std::lround(screen_height)));
    }

    [[nodiscard]] static bool isValidWorldPosition(const glm::vec3& world_pos) {
        return std::isfinite(world_pos.x) &&
               std::isfinite(world_pos.y) &&
               std::isfinite(world_pos.z) &&
               (world_pos.x != INVALID_WORLD_POS ||
                world_pos.y != INVALID_WORLD_POS ||
                world_pos.z != INVALID_WORLD_POS);
    }

    // Unproject screen pixel to world position (returns INVALID_WORLD_POS if invalid).
    // Perspective depth must be positive. Orthographic depth is signed: geometry at or
    // behind the eye plane is drawn and unprojects like any other. Callers holding a
    // depth query result should pass the DepthSample overload, which never mistakes a
    // failed query for a depth.
    [[nodiscard]] glm::vec3 unprojectPixel(float screen_x, float screen_y, float depth,
                                           float focal_length_mm = lfs::rendering::DEFAULT_FOCAL_LENGTH_MM,
                                           bool orthographic = false,
                                           float ortho_scale = lfs::rendering::DEFAULT_ORTHO_SCALE) const {
        if (!lfs::rendering::isValidViewDepth(depth, orthographic) ||
            (orthographic && (!std::isfinite(ortho_scale) || ortho_scale <= 0.0f))) {
            return glm::vec3(INVALID_WORLD_POS);
        }

        return lfs::rendering::unprojectScreenPoint(
            camera.R,
            camera.t,
            windowSize,
            screen_x,
            screen_y,
            depth,
            focal_length_mm,
            orthographic,
            ortho_scale);
    }

    [[nodiscard]] glm::vec3 unprojectPixel(float screen_x, float screen_y,
                                           const lfs::rendering::DepthSample& depth,
                                           float focal_length_mm = lfs::rendering::DEFAULT_FOCAL_LENGTH_MM,
                                           bool orthographic = false,
                                           float ortho_scale = lfs::rendering::DEFAULT_ORTHO_SCALE) const {
        if (!depth.hit())
            return glm::vec3(INVALID_WORLD_POS);
        return unprojectPixel(screen_x, screen_y, depth.view_depth, focal_length_mm, orthographic, ortho_scale);
    }
};
