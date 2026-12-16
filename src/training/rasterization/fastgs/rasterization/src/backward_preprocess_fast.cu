/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define FASTLFS_BACKWARD_SPLIT_TU
#include "backward_preprocess_detail.cuh"

namespace fast_lfs::rasterization::detail {

    void launch_dense_preprocess_fast(const DensePreprocessBackwardArgs& args) {
        if (args.mip_filter) {
            launch_dense_preprocess_for_sh<true, true, false>(args);
        } else {
            launch_dense_preprocess_for_sh<false, true, false>(args);
        }
    }

} // namespace fast_lfs::rasterization::detail
