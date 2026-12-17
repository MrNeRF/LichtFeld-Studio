/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define GSPLAT_DEFINE_PROJECTION_UT_KERNEL
#include "ProjectionUT3DGSFused.cuh"

namespace gsplat_lfs {

    void launch_projection_ut_fisheye(const ProjectionUTLaunch& launch, const bool thin_prism) {
        if (thin_prism)
            launch_projection_ut_camera<UtCamera::ThinPrismFisheye>(launch);
        else
            launch_projection_ut_camera<UtCamera::OpenCVFisheye>(launch);
    }

} // namespace gsplat_lfs
