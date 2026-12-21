/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "environment_math.hpp"
#include "point_cloud_raster.cuh"
#include "point_cloud_style.hpp"

#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::rendering::pcraster {

    namespace {

        constexpr std::uint64_t kEmptyPacked = ~0ULL;
        constexpr int kMaxPointRadiusPx = 32;
        // Matches DEPTH_FILTER_BRIGHTNESS in viewport/point_cloud.vert and the splat overlay.
        constexpr float kDepthFilterBrightness = 0.25f;

        __device__ inline float matMulRow(const float* M, int row, float x, float y, float z, float w) {
            return M[row + 0] * x + M[row + 4] * y + M[row + 8] * z + M[row + 12] * w;
        }

        // Maps any finite IEEE-754 float (including negative orthographic view depths)
        // to an order-preserving uint32 key so unsigned atomicMin selects the smallest
        // signed depth, and every finite key stays strictly below kEmptyPacked's high word.
        __device__ inline std::uint32_t encodeSortableFloat(float value) {
            if (value == 0.0f) {
                value = 0.0f;
            }
            const std::uint32_t bits = __float_as_uint(value);
            const std::uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
            return bits ^ mask;
        }

        __device__ inline float decodeSortableFloat(std::uint32_t key) {
            const std::uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
            return __uint_as_float(key ^ mask);
        }

        __device__ inline std::uint64_t packDepthColor(float depth, float r, float g, float b) {
            r = fminf(fmaxf(r, 0.0f), 1.0f);
            g = fminf(fmaxf(g, 0.0f), 1.0f);
            b = fminf(fmaxf(b, 0.0f), 1.0f);
            const std::uint32_t depth_u = encodeSortableFloat(depth);
            const std::uint32_t r8 = static_cast<std::uint32_t>(r * 255.0f + 0.5f);
            const std::uint32_t g8 = static_cast<std::uint32_t>(g * 255.0f + 0.5f);
            const std::uint32_t b8 = static_cast<std::uint32_t>(b * 255.0f + 0.5f);
            const std::uint32_t color = r8 | (g8 << 8) | (b8 << 16);
            return (static_cast<std::uint64_t>(depth_u) << 32) | static_cast<std::uint64_t>(color);
        }

        __global__ void clearPackedBuffer(std::uint64_t* buffer, int n) {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= n) {
                return;
            }
            buffer[idx] = kEmptyPacked;
        }

        __global__ void rasterizePointsKernel(LaunchParams params, std::uint64_t* packed_buffer) {
            const std::size_t idx =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= params.n_points) {
                return;
            }
            if (params.deleted_mask && params.deleted_mask[idx]) {
                return;
            }

            int transform_index = 0;
            if (params.transform_indices) {
                int t = params.transform_indices[idx];
                if (t < 0) {
                    t = 0;
                }
                if (t >= params.n_transforms) {
                    t = params.n_transforms > 0 ? params.n_transforms - 1 : 0;
                }
                transform_index = t;
            }
            if (params.visibility_mask && transform_index < params.n_visibility &&
                !params.visibility_mask[transform_index]) {
                return;
            }

            float x = params.positions[idx * 3 + 0];
            float y = params.positions[idx * 3 + 1];
            float z = params.positions[idx * 3 + 2];

            if (params.transforms && params.n_transforms > 0) {
                const float* M = &params.transforms[transform_index * 16];
                const float nx = matMulRow(M, 0, x, y, z, 1.0f);
                const float ny = matMulRow(M, 1, x, y, z, 1.0f);
                const float nz = matMulRow(M, 2, x, y, z, 1.0f);
                const float nw = matMulRow(M, 3, x, y, z, 1.0f);
                if (fabsf(nw) > 1e-6f) {
                    x = nx / nw;
                    y = ny / nw;
                    z = nz / nw;
                } else {
                    x = nx;
                    y = ny;
                    z = nz;
                }
            }

            bool desaturate = false;
            if (params.has_crop) {
                const float* T = params.crop.to_local;
                const float lx = matMulRow(T, 0, x, y, z, 1.0f);
                const float ly = matMulRow(T, 1, x, y, z, 1.0f);
                const float lz = matMulRow(T, 2, x, y, z, 1.0f);
                const bool inside = (lx >= params.crop.min[0] && lx <= params.crop.max[0] &&
                                     ly >= params.crop.min[1] && ly <= params.crop.max[1] &&
                                     lz >= params.crop.min[2] && lz <= params.crop.max[2]);
                const bool visible = params.crop.inverse ? !inside : inside;
                if (!visible) {
                    if (!params.crop.desaturate) {
                        return;
                    }
                    desaturate = true;
                }
            } else if (params.has_crop_ellipsoid) {
                const float* T = params.crop_ellipsoid.to_local;
                const float lx = matMulRow(T, 0, x, y, z, 1.0f);
                const float ly = matMulRow(T, 1, x, y, z, 1.0f);
                const float lz = matMulRow(T, 2, x, y, z, 1.0f);
                const float rx = fmaxf(fabsf(params.crop_ellipsoid.radii[0]), 1e-8f);
                const float ry = fmaxf(fabsf(params.crop_ellipsoid.radii[1]), 1e-8f);
                const float rz = fmaxf(fabsf(params.crop_ellipsoid.radii[2]), 1e-8f);
                const float norm = (lx * lx) / (rx * rx) +
                                   (ly * ly) / (ry * ry) +
                                   (lz * lz) / (rz * rz);
                const bool inside = norm <= 1.0f;
                const bool visible = params.crop_ellipsoid.inverse ? !inside : inside;
                if (!visible) {
                    if (!params.crop_ellipsoid.desaturate) {
                        return;
                    }
                    desaturate = true;
                }
            } else if (params.has_crop_polygon) {
                const auto& polygon = params.crop_polygon;
                const float* T = polygon.to_local;
                const float lx = matMulRow(T, 0, x, y, z, 1.0f);
                const float ly = matMulRow(T, 1, x, y, z, 1.0f);
                const float lz = matMulRow(T, 2, x, y, z, 1.0f);
                // |z| <= half depth and the even-odd rule over the outline, as in soft_crop_by_polygon.
                bool inside = fabsf(lz) <= polygon.half_depth && polygon.count >= 3;
                if (inside) {
                    bool crossing = false;
                    for (int i = 0, j = polygon.count - 1; i < polygon.count; j = i++) {
                        const float ax = polygon.vertices[2 * i];
                        const float ay = polygon.vertices[2 * i + 1];
                        const float bx = polygon.vertices[2 * j];
                        const float by = polygon.vertices[2 * j + 1];
                        if ((ay > ly) != (by > ly) && lx < (bx - ax) * (ly - ay) / (by - ay) + ax)
                            crossing = !crossing;
                    }
                    inside = crossing;
                }
                const bool visible = polygon.inverse ? !inside : inside;
                if (!visible) {
                    if (!polygon.desaturate) {
                        return;
                    }
                    desaturate = true;
                }
            }

            bool dim = false;
            if (params.has_view_volume) {
                const float* T = params.view_volume.to_local;
                const float lx = matMulRow(T, 0, x, y, z, 1.0f);
                const float ly = matMulRow(T, 1, x, y, z, 1.0f);
                const float lz = matMulRow(T, 2, x, y, z, 1.0f);
                const bool inside = (lx >= params.view_volume.min[0] && lx <= params.view_volume.max[0] &&
                                     ly >= params.view_volume.min[1] && ly <= params.view_volume.max[1] &&
                                     lz >= params.view_volume.min[2] && lz <= params.view_volume.max[2]);
                if (!inside) {
                    if (params.view_volume.cull_outside) {
                        return;
                    }
                    dim = true;
                }
            }

            const float* V = params.view;
            const float view_x = matMulRow(V, 0, x, y, z, 1.0f);
            const float view_y = matMulRow(V, 1, x, y, z, 1.0f);
            const float view_z = matMulRow(V, 2, x, y, z, 1.0f);

            float pixel_x = 0.0f;
            float pixel_y = 0.0f;
            float depth = 0.0f;

            if (params.equirectangular) {
                const float len = sqrtf(view_x * view_x + view_y * view_y + view_z * view_z);
                if (len <= 1e-6f) {
                    return;
                }
                const float dx = view_x / len;
                const float dy = view_y / len;
                const float dz = view_z / len;
                const auto uv = envmath::equirectUvForDirection({dx, dy, dz});
                pixel_x = uv.u * static_cast<float>(params.camera_width - 1) - static_cast<float>(params.origin_x);
                pixel_y = uv.v * static_cast<float>(params.camera_height - 1) - static_cast<float>(params.origin_y);
                if (!isfinite(pixel_x) || !isfinite(pixel_y) ||
                    pixel_x < 0.0f || pixel_x >= static_cast<float>(params.width) ||
                    pixel_y < 0.0f || pixel_y >= static_cast<float>(params.height)) {
                    return;
                }
                depth = len;
            } else {
                const float* P = params.view_proj;
                const float cx = matMulRow(P, 0, x, y, z, 1.0f);
                const float cy = matMulRow(P, 1, x, y, z, 1.0f);
                const float cz = matMulRow(P, 2, x, y, z, 1.0f);
                const float cw = matMulRow(P, 3, x, y, z, 1.0f);
                if (fabsf(cw) <= 1e-6f) {
                    return;
                }
                const float ndc_x = cx / cw;
                const float ndc_y = cy / cw;
                const float ndc_z = cz / cw;
                if (!isfinite(ndc_x) || !isfinite(ndc_y) || !isfinite(ndc_z) ||
                    ndc_x < -1.0f || ndc_x > 1.0f ||
                    ndc_y < -1.0f || ndc_y > 1.0f ||
                    ndc_z < 0.0f || ndc_z > 1.0f) {
                    return;
                }
                // Integer pixel indices sit at pixel centers: NDC spans the full
                // camera_width x camera_height, and index i covers [i, i + 1).
                pixel_x = (ndc_x * 0.5f + 0.5f) * static_cast<float>(params.camera_width) - 0.5f -
                          static_cast<float>(params.origin_x);
                pixel_y = (0.5f - ndc_y * 0.5f) * static_cast<float>(params.camera_height) - 0.5f -
                          static_cast<float>(params.origin_y);
                depth = params.orthographic ? -view_z : fmaxf(-view_z, 0.0f);
                if (!isfinite(depth) || (!params.orthographic && depth <= 0.0f)) {
                    return;
                }
            }

            const float voxel = fmaxf(params.voxel_size * params.scaling_modifier, 1e-5f);
            float radius_f = 0.0f;
            if (params.orthographic) {
                // ortho_scale is already pixels per world unit.
                const float pixels_per_world = fmaxf(params.ortho_scale, 1e-5f);
                radius_f = voxel * pixels_per_world * 0.5f;
            } else {
                radius_f = voxel * params.focal_y / fmaxf(depth, 1e-4f);
            }
            int radius = radius_f <= 0.5f
                             ? 0
                             : min(kMaxPointRadiusPx, static_cast<int>(ceilf(radius_f)));

            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;
            if (params.colors_u8) {
                r = static_cast<float>(params.colors_u8[idx * 3 + 0]) * (1.0f / 255.0f);
                g = static_cast<float>(params.colors_u8[idx * 3 + 1]) * (1.0f / 255.0f);
                b = static_cast<float>(params.colors_u8[idx * 3 + 2]) * (1.0f / 255.0f);
            } else {
                r = fminf(fmaxf(params.colors[idx * 3 + 0], 0.0f), 1.0f);
                g = fminf(fmaxf(params.colors[idx * 3 + 1], 0.0f), 1.0f);
                b = fminf(fmaxf(params.colors[idx * 3 + 2], 0.0f), 1.0f);
            }
            if (desaturate) {
                const float gray = 0.299f * r + 0.587f * g + 0.114f * b;
                r = r + (gray - r) * DESATURATE_BLEND;
                g = g + (gray - g) * DESATURATE_BLEND;
                b = b + (gray - b) * DESATURATE_BLEND;
            }
            if (dim) {
                const float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                r = g = b = lum * kDepthFilterBrightness;
            }

            // Match the selection-group and additive/subtractive preview colors
            // used by the Vulkan point renderer. Unmarked points keep their RGB.
            const unsigned group = params.selection_mask ? params.selection_mask[idx] : 0;
            const bool committed = group != 0;
            const bool in_preview = params.preview_mask && params.preview_mask[idx] != 0;
            const bool preview = in_preview && (params.preview_additive ? !committed : committed);
            if (!dim && params.selection_colors && (committed || preview)) {
                const float* tint = params.selection_colors + 4 * (preview ? SELECTION_PREVIEW_COLOR_INDEX : group);
                const float blend = preview ? SELECTION_PREVIEW_BLEND : SELECTION_COMMITTED_BLEND;
                r += (tint[0] - r) * blend;
                g += (tint[1] - g) * blend;
                b += (tint[2] - b) * blend;
                const float scale = preview ? SELECTION_PREVIEW_SCALE : SELECTION_COMMITTED_SCALE;
                const float base_r = static_cast<float>(max(radius, 1));
                radius = min(kMaxPointRadiusPx,
                             static_cast<int>(ceilf(fmaxf(base_r + 1.0f, base_r * scale))));
            }

            const std::uint64_t packed = packDepthColor(depth, r, g, b);
            const int center_x = static_cast<int>(rintf(pixel_x));
            const int center_y = static_cast<int>(rintf(pixel_y));

            if (radius == 0) {
                if (center_x >= 0 && center_x < params.width &&
                    center_y >= 0 && center_y < params.height) {
                    const int off = center_y * params.width + center_x;
                    if (packed < packed_buffer[off]) {
                        atomicMin(reinterpret_cast<unsigned long long*>(&packed_buffer[off]),
                                  static_cast<unsigned long long>(packed));
                    }
                }
                return;
            }

            const int r_sq = radius * radius;
            const int y0 = max(0, center_y - radius);
            const int y1 = min(params.height - 1, center_y + radius);
            const int x0 = max(0, center_x - radius);
            const int x1 = min(params.width - 1, center_x + radius);

            for (int yy = y0; yy <= y1; ++yy) {
                const int dy = yy - center_y;
                const int dy2 = dy * dy;
                const int row_off = yy * params.width;
                for (int xx = x0; xx <= x1; ++xx) {
                    const int dx = xx - center_x;
                    if (dx * dx + dy2 > r_sq) {
                        continue;
                    }
                    const int off = row_off + xx;
                    if (packed < packed_buffer[off]) {
                        atomicMin(reinterpret_cast<unsigned long long*>(&packed_buffer[off]),
                                  static_cast<unsigned long long>(packed));
                    }
                }
            }
        }

        __global__ void unpackKernel(const std::uint64_t* packed_buffer,
                                     int width, int height, int channels,
                                     float bg_r, float bg_g, float bg_b, float bg_a,
                                     bool transparent,
                                     float* image, float* depth) {
            const int x = blockIdx.x * blockDim.x + threadIdx.x;
            const int y = blockIdx.y * blockDim.y + threadIdx.y;
            if (x >= width || y >= height) {
                return;
            }
            const int idx = y * width + x;
            const int pixel_count = width * height;

            const std::uint64_t packed = packed_buffer[idx];
            if (packed == kEmptyPacked) {
                image[0 * pixel_count + idx] = bg_r;
                image[1 * pixel_count + idx] = bg_g;
                image[2 * pixel_count + idx] = bg_b;
                if (channels == 4) {
                    image[3 * pixel_count + idx] = transparent ? 0.0f : bg_a;
                }
                depth[idx] = kEmptyViewDepth;
                return;
            }

            const std::uint32_t color_u = static_cast<std::uint32_t>(packed & 0xFFFFFFFFu);
            const std::uint32_t depth_u = static_cast<std::uint32_t>(packed >> 32);
            const float depth_v = decodeSortableFloat(depth_u);

            image[0 * pixel_count + idx] = static_cast<float>(color_u & 0xFFu) / 255.0f;
            image[1 * pixel_count + idx] = static_cast<float>((color_u >> 8) & 0xFFu) / 255.0f;
            image[2 * pixel_count + idx] = static_cast<float>((color_u >> 16) & 0xFFu) / 255.0f;
            if (channels == 4) {
                image[3 * pixel_count + idx] = 1.0f;
            }
            depth[idx] = depth_v;
        }

    } // namespace

    cudaError_t launchPointCloudRaster(const LaunchParams& request) {
        LaunchParams params = request;
        if (params.camera_width <= 0 || params.camera_height <= 0) {
            params.camera_width = params.width;
            params.camera_height = params.height;
        }
        if (params.width <= 0 || params.height <= 0 || params.n_points == 0 ||
            (params.channels != 3 && params.channels != 4) ||
            !params.positions || (!params.colors && !params.colors_u8) ||
            !params.image || !params.depth) {
            return cudaErrorInvalidValue;
        }

        const std::size_t pixels = static_cast<std::size_t>(params.width) *
                                   static_cast<std::size_t>(params.height);
        std::uint64_t* packed = params.packed_scratch;
        const bool owns_packed = (packed == nullptr);
        cudaError_t status = cudaSuccess;
        if (owns_packed) {
            status = cudaMallocAsync(reinterpret_cast<void**>(&packed),
                                     pixels * sizeof(std::uint64_t), params.stream);
            if (status != cudaSuccess) {
                return status;
            }
        }

        const int clear_threads = 256;
        const int clear_blocks = static_cast<int>((pixels + clear_threads - 1) / clear_threads);
        clearPackedBuffer<<<clear_blocks, clear_threads, 0, params.stream>>>(
            packed, static_cast<int>(pixels));
        if ((status = cudaGetLastError()) != cudaSuccess) {
            if (owns_packed) {
                cudaFreeAsync(packed, params.stream);
            }
            return status;
        }

        const int raster_threads = 256;
        const int raster_blocks =
            static_cast<int>((params.n_points + raster_threads - 1) / raster_threads);
        rasterizePointsKernel<<<raster_blocks, raster_threads, 0, params.stream>>>(params, packed);
        if ((status = cudaGetLastError()) != cudaSuccess) {
            if (owns_packed) {
                cudaFreeAsync(packed, params.stream);
            }
            return status;
        }

        const dim3 unpack_threads(16, 16);
        const dim3 unpack_blocks((params.width + unpack_threads.x - 1) / unpack_threads.x,
                                 (params.height + unpack_threads.y - 1) / unpack_threads.y);
        unpackKernel<<<unpack_blocks, unpack_threads, 0, params.stream>>>(
            packed,
            params.width, params.height, params.channels,
            params.bg_r, params.bg_g, params.bg_b, params.bg_a,
            params.transparent_background,
            params.image, params.depth);
        status = cudaGetLastError();
        if (owns_packed) {
            cudaFreeAsync(packed, params.stream);
        }
        return status;
    }

} // namespace lfs::rendering::pcraster
