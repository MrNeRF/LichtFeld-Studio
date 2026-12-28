/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cuda_runtime.h>

namespace lfs::rendering::exportpp {

    // u8 HWC [num_pixels, src_channels] -> float CHW rgb planes (*1/255); alpha
    // (from channel 3) written only when non-null.
    cudaError_t launchUnpackU8Hwc(const unsigned char* src, int num_pixels, int src_channels,
                                  float* rgb_chw, float* alpha, cudaStream_t stream);

    // float CHW rgb planes (+ optional alpha) -> u8 HWC, clamped and rounded.
    cudaError_t launchPackChwU8Hwc(const float* rgb_chw, const float* alpha, unsigned char* dst,
                                   int num_pixels, int dst_channels, cudaStream_t stream);

    struct CompositeParams {
        float rotation[9]; // camera rotation, glm::mat3 memory order (column-major)
        int full_width = 0;
        int full_height = 0;
        int band_width = 0;
        int band_height = 0;
        int y_offset = 0;
        float focal_x = 0.0f;
        float focal_y = 0.0f;
        float center_x = 0.0f;
        float center_y = 0.0f;
        bool equirect_view = false;
        bool orthographic = false;
        float exposure_factor = 1.0f;
        float env_rot_cos = 1.0f;
        float env_rot_sin = 0.0f;
        int env_width = 0;
        int env_height = 0;
        bool env_display_referred = false;
    };

    struct SkyboxCompositeParams {
        float rotation[9];             // camera rotation, glm::mat3 memory order (column-major)
        float skybox_world_to_data[9]; // visualizer -> data world basis, column-major
        float coeffs[48];              // [K, 3] row-major SH coefficients
        const float* res_rgb = nullptr;
        int res_width = 0;
        int res_height = 0;
        float res_el_min = -0.04f;
        float res_e1[3] = {1.0f, 0.0f, 0.0f};
        float res_e2[3] = {0.0f, 0.0f, 1.0f};
        float res_u[3] = {0.0f, -1.0f, 0.0f};
        int degree = 3;
        int full_width = 0;
        int full_height = 0;
        int band_width = 0;
        int band_height = 0;
        int y_offset = 0;
        int sample_stride = 1;
        float focal_x = 0.0f;
        float focal_y = 0.0f;
        float center_x = 0.0f;
        float center_y = 0.0f;
        bool equirect_view = false;
        bool orthographic = false;
        float exposure_factor = 1.0f;
        float env_rot_cos = 1.0f;
        float env_rot_sin = 0.0f;
    };

    // out u8 HWC RGB = mix(shaded_environment, rgb, alpha) with straight alpha;
    // environment directions use full-image coordinates (band at y_offset).
    cudaError_t launchCompositeEnvironmentBand(const CompositeParams& params, const float* env_pixels,
                                               const float* rgb_chw, const float* alpha, unsigned char* dst,
                                               cudaStream_t stream);

    // out u8 HWC RGB = mix(max(sh_skybox * exposure_factor, 0), rgb, alpha) with straight alpha.
    cudaError_t launchCompositeSkyboxBand(const SkyboxCompositeParams& params, const float* rgb_chw,
                                          const float* alpha, unsigned char* dst, cudaStream_t stream);

    // out float RGB = mix(max(sh_skybox * exposure_factor, 0), rgb, alpha) with straight alpha.
    // Supports HWC ([H,W,4] -> [H,W,3]) when is_hwc is true and CHW ([4,H,W] -> [3,H,W]) otherwise.
    cudaError_t launchCompositeSkyboxRgbaFloat(const SkyboxCompositeParams& params, const float* rgba_src,
                                               float* rgb_dst, bool is_hwc, bool flip_y, cudaStream_t stream);

} // namespace lfs::rendering::exportpp
