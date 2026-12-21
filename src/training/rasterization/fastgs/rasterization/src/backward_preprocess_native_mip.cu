/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define FASTLFS_BACKWARD_SPLIT_TU
#include "backward_preprocess_detail.cuh"

namespace fast_lfs::rasterization::detail {

    void launch_dense_preprocess_native_mip(const DensePreprocessBackwardArgs& args) {
        if (args.grad_w2c)
            launch_dense_preprocess_for_sh<true, false, true>(args, args.lens);
        else
            launch_dense_preprocess_for_sh<true, false, false>(args, args.lens);
    }

} // namespace fast_lfs::rasterization::detail
