/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define GSPLAT_DEFINE_PROJECTION_UT_KERNEL
#include "Projection.h"
#include "ProjectionUT3DGSFused.cuh"

namespace gsplat_lfs {

    void launch_projection_ut_pinhole(const ProjectionUTLaunch& launch, const bool distorted) {
        if (distorted)
            launch_projection_ut_camera<UtCamera::OpenCVPinhole>(launch);
        else
            launch_projection_ut_camera<UtCamera::PerfectPinhole>(launch);
    }

    void launch_projection_ut_3dgs_fused_kernel(
        Workspace& saved,
        // inputs
        const float* means,     // [N, 3]
        const float* quats,     // [N, 4]
        const float* scales,    // [N, 3]
        const float* opacities, // [N] optional (can be nullptr)
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional for rolling shutter (can be nullptr)
        const float* Ks,        // [C, 3, 3]
        uint32_t N,
        uint32_t C,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        CameraModelType camera_model,
        // uncented transform
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,     // [C, 6] or [C, 4] optional (can be nullptr)
        const float* tangential_coeffs, // [C, 2] optional (can be nullptr)
        const float* thin_prism_coeffs, // [C, 2] optional (can be nullptr)
        // outputs
        int32_t* radii,       // [C, N, 2]
        float* means2d,       // [C, N, 2]
        float* depths,        // [C, N]
        float* conics,        // [C, N, 3]
        float* compensations, // [C, N] optional (can be nullptr)
        float* dilations,     // [C, N] optional (can be nullptr)
        cudaStream_t stream) {
        const ProjectionUTLaunch launch{
            .workspace = saved,
            .means = means,
            .quats = quats,
            .scales = scales,
            .opacities = opacities,
            .viewmats0 = viewmats0,
            .viewmats1 = viewmats1,
            .Ks = Ks,
            .N = N,
            .C = C,
            .image_width = image_width,
            .image_height = image_height,
            .eps2d = eps2d,
            .near_plane = near_plane,
            .far_plane = far_plane,
            .radius_clip = radius_clip,
            .ut_params = ut_params,
            .rs_type = rs_type,
            .radial_coeffs = radial_coeffs,
            .tangential_coeffs = tangential_coeffs,
            .thin_prism_coeffs = thin_prism_coeffs,
            .radii = radii,
            .means2d = means2d,
            .depths = depths,
            .conics = conics,
            .compensations = compensations,
            .dilations = dilations,
            .stream = stream,
        };
        switch (camera_model) {
        case CameraModelType::PINHOLE:
            launch_projection_ut_pinhole(
                launch, radial_coeffs != nullptr || tangential_coeffs != nullptr || thin_prism_coeffs != nullptr);
            return;
        case CameraModelType::FISHEYE: launch_projection_ut_fisheye(launch, false); return;
        case CameraModelType::THIN_PRISM_FISHEYE: launch_projection_ut_fisheye(launch, true); return;
        case CameraModelType::EQUIRECTANGULAR: launch_projection_ut_equirect(launch); return;
        default: launch_projection_ut_camera<UtCamera::Unsupported>(launch); return;
        }
    }

} // namespace gsplat_lfs
