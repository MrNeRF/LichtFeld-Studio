/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define GSPLAT_DEFINE_PROJECTION_UT_KERNEL
#include "ProjectionUT3DGSFused.cuh"

namespace gsplat_lfs {

    void launch_projection_ut_equirect(const ProjectionUTLaunch& launch) {
        launch_projection_ut_camera<UtCamera::Equirectangular>(launch);
    }

} // namespace gsplat_lfs
