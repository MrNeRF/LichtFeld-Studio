/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "rig_depth_geometry.hpp"
#include "rig_frontend.hpp"
#include "rig_state.hpp"
#include <memory>
#include <optional>
#include <slam/session.hpp>
#include <span>

namespace lfs::slam {
    struct RigImageSupport {
        int width = 0, height = 0;
        std::vector<uint8_t> valid;
        std::array<uint8_t, 3> border_color{};
        size_t padding_pixels = 0;
        bool detected = false;
        bool contains(double x, double y, double footprint_x = 1., double footprint_y = 1.) const;
        // True only for a detected rim with padding and surviving interior pixels.
        bool establishesRecordingBound() const;
    };
    RigImageSupport deriveRigImageSupport(const rig::RigFrontendCamera&, const core::Tensor& rgb);
    Eigen::Vector2d rigRectificationFootprint(const rig::RigFrontendCamera&,
                                              const Eigen::Matrix3d& sensor_from_face,
                                              double x, double y, double fx, double fy, double cx, double cy);
    void sampleRigImageArea(const uint8_t* pixels, int width, int height, double x, double y,
                            double footprint_x, double footprint_y, uint8_t* output);

    // Each perspective view retains one physical sensor centre. Six overlapping
    // directions cover its valid sphere, including supported negative-Z rays.
    class RigDepthProjector {
    public:
        explicit RigDepthProjector(const rig::RigFrontendOptions&, int face_extent = kRigDepthFaceExtent);
        ~RigDepthProjector();
        int faceExtent() const;
        static Eigen::Matrix3d faceRotation(unsigned face) { return rigDepthFaceRotation(face); }
        static bool admitViewPixel(double bx, double by, double bz, double& x, double& y,
                                   int extent = kRigDepthFaceExtent) {
            return rigDepthAdmitViewPixel(bx, by, bz, x, y, extent);
        }
        static std::optional<unsigned> uniqueAdmittedFace(const Eigen::Vector3d& sensor_bearing) {
            return rigDepthUniqueAdmittedFace(sensor_bearing);
        }
        static std::optional<uint32_t> tryViewId(uint64_t pair_index, unsigned lens, unsigned face) {
            return rigTryDepthViewId(pair_index, lens, face);
        }
        // Measurements and image rectification are independent of the chosen
        // depth estimator's fitting requirements.
        CameraSample observe(const rig::FramePose&, unsigned lens, unsigned face,
                             std::span<const rig::DepthObservation>) const;
        bool usable(unsigned lens, unsigned face) const;
        void rectify(CameraSample&, const core::Tensor& rgb, const core::Tensor& source_mask = {}) const;
        void updatePose(CameraSample&, const rig::FramePose&) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace lfs::slam
