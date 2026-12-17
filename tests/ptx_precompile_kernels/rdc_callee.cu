/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Relocatable device code for lichtfeld_ptx_precompile_tests: rdc_kernels.cu
// calls this function across translation units, so the driver must link both
// objects at run time, as it links the vendored PopSift in the application.

__device__ float lfs_ptx_test_rdc_scale(const float x) {
    return x * 3.0f + 0.5f;
}
