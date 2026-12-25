/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "backward_detail.h"
#include "kernels_backward.cuh"
#include "utils.h"

namespace fast_lfs::rasterization::detail {

    template <bool MIP_FILTER, bool DISABLED_FEATURES, bool CAMERA_GRAD, typename... NativeLensArg>
    inline void launch_dense_preprocess_for_sh(const DensePreprocessBackwardArgs& args,
                                               const NativeLensArg&... native_lens) {
        auto launch = [&]<int ACTIVE_SH_BASES>() {
            kernels::backward::preprocess_backward_cu<MIP_FILTER, ACTIVE_SH_BASES, DISABLED_FEATURES, CAMERA_GRAD,
                                                      NativeLensArg...>
                <<<div_round_up(args.n_primitives, config::block_size_preprocess_backward),
                   config::block_size_preprocess_backward, 0, args.stream>>>(
                    args.means,
                    args.scales_raw,
                    args.rotations_raw,
                    args.sh_coefficients_rest,
                    args.w2c,
                    args.cam_position,
                    args.raw_opacities,
                    args.active_block_flag,
                    args.primitive_work_indices,
                    args.primitive_touched,
                    args.projected_geometry,
                    args.projected_attrs,
                    args.grad_geom_helper,
                    args.grad_color_helper,
                    args.grad_depth_helper,
                    args.grad_edge_helper,
                    args.grad_depth_plane_helper,
                    (args.grad_normal != nullptr) ? args.grad_normal_helper : nullptr,
                    args.grad_w2c,
                    args.grad_cam_position,
                    (args.densification_error_map == nullptr && args.densification_type == DensificationType::None) ? args.densification_weight : nullptr,
                    (args.densification_error_map == nullptr && args.densification_type == DensificationType::None) ? args.densification_error : nullptr,
                    (args.effective_blend_dens_type == DensificationType::MRNF) ? args.densification_weight : nullptr,
                    (args.effective_blend_dens_type != DensificationType::None) ? args.densification_error : nullptr,
                    args.edge_score_out,
                    args.blend_peak_out,
                    args.n_primitives,
                    args.w_f,
                    args.h_f,
                    args.fx,
                    args.fy,
                    args.cx,
                    args.cy,
                    args.clip_left,
                    args.clip_right,
                    args.clip_top,
                    args.clip_bottom,
                    args.dilation_scale,
                    args.surface_depth,
                    args.sh_layout_slots,
                    args.fused_adam,
                    args.shN_value_bounds,
                    args.shN_value_n_cells,
                    args.shN_value_bits,
                    native_lens...);
            LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.preprocess_backward");
        };
        if (args.active_sh_bases <= 1) {
            launch.template operator()<1>();
        } else if (args.active_sh_bases <= 4) {
            launch.template operator()<4>();
        } else if (args.active_sh_bases <= 9) {
            launch.template operator()<9>();
        } else {
            launch.template operator()<16>();
        }
    }

} // namespace fast_lfs::rasterization::detail
