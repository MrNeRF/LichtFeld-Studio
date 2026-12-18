/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::rendering::pcraster {

    struct CropBox {
        float to_local[16];
        float min[3];
        float max[3];
        bool inverse;
        bool desaturate;
    };

    struct CropEllipsoid {
        float to_local[16];
        float radii[3];
        bool inverse;
        bool desaturate;
    };

    // Empty depth sentinel matching lfs::rendering::EMPTY_VIEW_DEPTH (1e10 >= MAX_VALID_VIEW_DEPTH).
    inline constexpr float kEmptyViewDepth = 1.0e10f;

    // Extruded polygon: the outline (x, y pairs) in local XY over |z| <= half_depth.
    inline constexpr int kMaxCropPolygonVertices = 64;
    struct CropPolygon {
        float to_local[16];
        float vertices[2 * kMaxCropPolygonVertices];
        int count;
        float half_depth;
        bool inverse;
        bool desaturate;
    };

    // Camera-relative depth filter: an oriented box independent of the crop
    // volumes, so both compose. Points outside are dimmed, or dropped when
    // cull_outside is set.
    struct ViewVolume {
        float to_local[16]; // column-major world -> box
        float min[3];
        float max[3];
        bool cull_outside;
    };

    struct LaunchParams {
        const float* positions;
        const float* colors;
        const std::uint8_t* colors_u8; // optional packed [N, 3] uint8 colors (avoids Float32 expansion)
        const float* transforms;       // [n_transforms, 16] column-major or null
        const std::int32_t* transform_indices;
        const std::uint8_t* visibility_mask;
        const bool* deleted_mask;
        const std::uint8_t* selection_mask;
        const std::uint8_t* preview_mask;
        const float* selection_colors; // [258, 4], matches PointCloudOverlayState
        bool preview_additive;
        std::size_t n_points;
        int n_transforms;
        int n_visibility;
        bool has_crop;
        CropBox crop;
        bool has_crop_ellipsoid;
        CropEllipsoid crop_ellipsoid;
        bool has_crop_polygon;
        CropPolygon crop_polygon;
        bool has_view_volume; // disabled when false (the zero-initialized default)
        ViewVolume view_volume;
        float view[16];
        float view_proj[16];
        int width;
        int height;
        // A clipped target keeps the full camera: points project into
        // camera_width x camera_height and land at pixel - origin in the target.
        // A zero camera size means the target is the whole camera.
        int camera_width;
        int camera_height;
        int origin_x;
        int origin_y;
        int channels;
        bool equirectangular;
        bool orthographic;
        float ortho_scale; // pixels per world unit
        float focal_y;
        float voxel_size;
        float scaling_modifier;
        float far_plane;
        float bg_r;
        float bg_g;
        float bg_b;
        float bg_a;
        bool transparent_background;
        float* image;
        float* depth;
        std::uint64_t* packed_scratch; // optional caller-owned [width * height] scratch buffer
        cudaStream_t stream;
    };

    // Returns cudaSuccess on success. The image and depth pointers must point to
    // device memory of size [channels, height, width] and [1, height, width]
    // respectively.
    cudaError_t launchPointCloudRaster(const LaunchParams& params);

} // namespace lfs::rendering::pcraster
