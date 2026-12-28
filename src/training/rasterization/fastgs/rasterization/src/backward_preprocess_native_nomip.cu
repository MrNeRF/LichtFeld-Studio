/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define FASTLFS_BACKWARD_SPLIT_TU
#include "backward_preprocess_detail.cuh"

namespace fast_lfs::rasterization::detail {

    void launch_dense_preprocess_native_nomip(const DensePreprocessBackwardArgs& args) {
        const auto launch = [&](const auto& lens) {
            if (args.grad_w2c)
                launch_dense_preprocess_for_sh<false, false, true>(args, lens);
            else
                launch_dense_preprocess_for_sh<false, false, false>(args, lens);
        };
        if (args.rolling.samples)
            launch(rolling_lens(args.lens, args.rolling));
        else
            dispatch_native_lens(args.lens, args.surface_depth && args.grad_depth_plane_helper, launch);
    }

} // namespace fast_lfs::rasterization::detail
