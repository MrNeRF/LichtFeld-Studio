/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#version 450
#extension GL_GOOGLE_include_directive : require
#define LFS_EQUIRECT_GLSL
#include "../../../../rendering/rasterizer/vulkan/shader/src/slang/equirect_projection.inc"

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// Scalar packing preserves contiguous tensor [N,3] storage (12 bytes/point).
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer VertexValues {
    float values[];
};
// RGBA8 colors, one word per point.
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer VertexColors {
    uint values[];
};
layout(set = 0, binding = 7) readonly buffer VertexAddresses {
    uint64_t positions_address;
    uint64_t colors_address;
};

layout(set = 0, binding = 0) readonly buffer ModelTransforms {
    mat4 model_transforms[];
};

layout(set = 0, binding = 1) readonly buffer TransformIndices {
    int transform_indices[];
};

layout(set = 0, binding = 2) readonly buffer Visibility {
    uint visibility_mask[];
};

layout(set = 0, binding = 3) readonly buffer SelectionMask {
    uint selection_mask[];
};

layout(set = 0, binding = 4) readonly buffer PreviewSelectionMask {
    uint preview_selection_mask[];
};

layout(set = 0, binding = 5) readonly buffer SelectionColors {
    vec4 selection_colors[];
};

layout(set = 0, binding = 6) readonly buffer DeletedMask {
    uint deleted_mask[];
};

// Crop polygon outline in its local XY plane; read only with FLAG_CROP_POLYGON.
layout(set = 0, binding = 8) readonly buffer CropPolygon {
    vec2 crop_polygon[];
};

// Optional original-vertex index map when points are spatially reordered into chunks.
layout(set = 0, binding = 9) readonly buffer PointOrder {
    uint point_order[];
};

// Depth filter, read only with FLAG_VIEW_VOLUME. Box: world -> box columns in
// [0..3], min in [4], max in [5]. With FLAG_VIEW_VOLUME_WINDOW it is a screen
// window instead: [0] = NDC half extent (xy) and center (zw), and the view
// depth runs from -[5].z to -[4].z.
layout(set = 0, binding = 10) readonly buffer ViewVolume {
    vec4 view_volume[];
};

layout(push_constant) uniform PushConstants {
    mat4 view_proj;
    mat4 view;
    mat4 crop_to_local;
    vec4 crop_min;             // xyz = min (polygon: x = half depth, y = vertex count), w = depth view min
    vec4 crop_max;             // xyz = max, w unused
    vec4 voxel_focal_ortho;    // x = voxel_size * scaling_modifier, y = focal_y, z = ortho pixels per world unit (ortho_scale), w = depth_view
    ivec4 counts;              // x = n_transforms, y = n_visibility, z = flags, w = max_point_size
} pc;

const int FLAG_HAS_CROP        = 1 << 0;
const int FLAG_CROP_INVERSE    = 1 << 1;
const int FLAG_CROP_DESATURATE = 1 << 2;
const int FLAG_ORTHOGRAPHIC    = 1 << 3;
const int FLAG_HAS_INDICES     = 1 << 4;
const int FLAG_HAS_SELECTION   = 1 << 5;
const int FLAG_HAS_PREVIEW     = 1 << 6;
const int FLAG_PREVIEW_ADD     = 1 << 7;
const int FLAG_HAS_DELETED     = 1 << 9;
const int FLAG_CROP_ELLIPSOID  = 1 << 10;
const int FLAG_EQUIRECTANGULAR = 1 << 11;
const int FLAG_CROP_POLYGON    = 1 << 12;
const int FLAG_HAS_POINT_ORDER = 1 << 13;
const int FLAG_VIEW_VOLUME     = 1 << 16;
const int FLAG_VIEW_VOLUME_CULL = 1 << 17;
const int FLAG_VIEW_VOLUME_WINDOW = 1 << 18;
const uint SELECTION_GROUP_MAX = 255u;
const uint SELECTION_PREVIEW_COLOR_INDEX = 256u;
const float SELECTION_COMMITTED_BLEND = 0.75;
const float SELECTION_PREVIEW_BLEND = 0.9;
const float SELECTION_COMMITTED_SCALE = 1.35;
const float SELECTION_PREVIEW_SCALE = 1.6;
const float DESATURATE_BLEND = 0.75;
// Matches the splat overlay's dimming outside the depth filter.
const float DEPTH_FILTER_BRIGHTNESS = 0.25;

#define PC_N_TRANSFORMS    pc.counts.x
#define PC_N_VISIBILITY    pc.counts.y
#define PC_FLAGS           pc.counts.z
#define PC_MAX_POINT_SIZE  pc.counts.w

layout(location = 0) out vec3 v_color;
layout(location = 1) out float v_view_depth;

void reject() {
    // Push the vertex outside the NDC cube; gl_PointSize = 0 also nukes any
    // residual fragment coverage from drivers that ignore offscreen positions.
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    v_color = vec3(0.0);
    v_view_depth = 0.0;
}

void main() {
    uint first = uint(gl_VertexIndex) * 3u;
    VertexValues positions = VertexValues(positions_address);
    vec3 in_position = vec3(positions.values[first], positions.values[first + 1u], positions.values[first + 2u]);
    if (any(isnan(in_position))) {
        reject();
        return;
    }

    uint mask_idx = uint(gl_VertexIndex);
    if ((PC_FLAGS & FLAG_HAS_POINT_ORDER) != 0 &&
        (PC_FLAGS & (FLAG_HAS_DELETED | FLAG_HAS_SELECTION | FLAG_HAS_PREVIEW)) != 0) {
        mask_idx = point_order[gl_VertexIndex];
    }

    if ((PC_FLAGS & FLAG_HAS_DELETED) != 0 &&
        ((deleted_mask[mask_idx >> 2u] >> ((mask_idx & 3u) * 8u)) & 0xFFu) != 0u) {
        reject();
        return;
    }

    int t_idx = 0;
    if (PC_N_TRANSFORMS > 0) {
        if ((PC_FLAGS & FLAG_HAS_INDICES) != 0) {
            t_idx = transform_indices[gl_VertexIndex];
            if (t_idx < 0) {
                t_idx = 0;
            } else if (t_idx >= PC_N_TRANSFORMS) {
                t_idx = PC_N_TRANSFORMS - 1;
            }
        }
        if (PC_N_VISIBILITY > 0 && t_idx < PC_N_VISIBILITY &&
            visibility_mask[t_idx] == 0u) {
            reject();
            return;
        }
    }

    vec3 ws = in_position;
    if (PC_N_TRANSFORMS > 0) {
        mat4 m = model_transforms[t_idx];
        vec4 transformed = m * vec4(in_position, 1.0);
        if (abs(transformed.w) > 1e-6) {
            ws = transformed.xyz / transformed.w;
        } else {
            ws = transformed.xyz;
        }
    }

    bool desaturate = false;
    if ((PC_FLAGS & FLAG_HAS_CROP) != 0) {
        vec3 local = (pc.crop_to_local * vec4(ws, 1.0)).xyz;
        bool inside = false;
        if ((PC_FLAGS & FLAG_CROP_ELLIPSOID) != 0) {
            vec3 radii = max(abs(pc.crop_min.xyz), vec3(1e-8));
            float norm = dot(local / radii, local / radii);
            inside = norm <= 1.0;
        } else if ((PC_FLAGS & FLAG_CROP_POLYGON) != 0) {
            // |z| <= half depth and the even-odd rule over the outline, as in soft_crop_by_polygon.
            int count = int(pc.crop_min.y);
            inside = abs(local.z) <= pc.crop_min.x && count >= 3;
            if (inside) {
                bool crossing = false;
                vec2 b = crop_polygon[count - 1];
                for (int i = 0; i < count; ++i) {
                    vec2 a = crop_polygon[i];
                    if ((a.y > local.y) != (b.y > local.y) &&
                        local.x < (b.x - a.x) * (local.y - a.y) / (b.y - a.y) + a.x) {
                        crossing = !crossing;
                    }
                    b = a;
                }
                inside = crossing;
            }
        } else {
            inside = all(greaterThanEqual(local, pc.crop_min.xyz)) &&
                     all(lessThanEqual(local, pc.crop_max.xyz));
        }
        bool visible = ((PC_FLAGS & FLAG_CROP_INVERSE) != 0) ? !inside : inside;
        if (!visible) {
            if ((PC_FLAGS & FLAG_CROP_DESATURATE) == 0) {
                reject();
                return;
            }
            desaturate = true;
        }
    }

    vec4 view_pos = pc.view * vec4(ws, 1.0);
    bool equirectangular = (PC_FLAGS & FLAG_EQUIRECTANGULAR) != 0;
    bool orthographic = (PC_FLAGS & FLAG_ORTHOGRAPHIC) != 0;
    float view_z_positive = -view_pos.z;
    vec4 clip;
    if (equirectangular) {
        float distance = length(view_pos.xyz);
        if (distance <= 1e-6) {
            reject();
            return;
        }
        vec2 uv = lfs_equirect_uv(view_pos.xyz / distance);
        clip = pc.view_proj * vec4(0.0, 0.0, -distance, 1.0);
        clip.xy = (2.0 * uv - 1.0) * clip.w;
        view_z_positive = distance;
    } else {
        clip = pc.view_proj * vec4(ws, 1.0);
        if (!orthographic && view_z_positive < 1e-4) {
            reject();
            return;
        }
    }

    if (abs(clip.w) <= 1e-6) {
        reject();
        return;
    }

    // The depth filter composes with the crop: outside points dim, or drop when culling.
    bool dim = false;
    if ((PC_FLAGS & FLAG_VIEW_VOLUME) != 0) {
        bool inside;
        if ((PC_FLAGS & FLAG_VIEW_VOLUME_WINDOW) != 0) {
            vec2 ndc = clip.xy / clip.w;
            inside = all(lessThanEqual(abs(ndc - view_volume[0].zw), view_volume[0].xy)) &&
                     view_z_positive >= -view_volume[5].z && view_z_positive <= -view_volume[4].z;
        } else {
            mat4 to_local = mat4(view_volume[0], view_volume[1], view_volume[2], view_volume[3]);
            vec3 local = (to_local * vec4(ws, 1.0)).xyz;
            inside = all(greaterThanEqual(local, view_volume[4].xyz)) &&
                     all(lessThanEqual(local, view_volume[5].xyz));
        }
        if (!inside) {
            if ((PC_FLAGS & FLAG_VIEW_VOLUME_CULL) != 0) {
                reject();
                return;
            }
            dim = true;
        }
    }

    float voxel = max(pc.voxel_focal_ortho.x, 1e-5);
    float radius_px;
    if (orthographic && !equirectangular) {
        float pixels_per_world = max(pc.voxel_focal_ortho.z, 1e-5);
        radius_px = max(0.75, voxel * pixels_per_world * 0.5);
    } else {
        float focal_y = max(pc.voxel_focal_ortho.y, 1.0);
        radius_px = max(0.75, voxel * focal_y / max(view_z_positive, 1e-4));
    }

    float max_size = float(PC_MAX_POINT_SIZE > 0 ? PC_MAX_POINT_SIZE : 64);
    // Floor at 1.5 px (radius 0.75 > sqrt(0.5)) so circular point discs never drop out at pixel corners.
    float diameter_px = clamp(2.0 * radius_px, 1.5, max_size);

    vec3 color = unpackUnorm4x8(VertexColors(colors_address).values[gl_VertexIndex]).rgb;
    if (desaturate) {
        float gray = dot(color, vec3(0.299, 0.587, 0.114));
        color = mix(color, vec3(gray), DESATURATE_BLEND);
    }
    if (dim) {
        color = vec3(dot(color, vec3(0.2126, 0.7152, 0.0722)) * DEPTH_FILTER_BRIGHTNESS);
    }

    if (!dim) {
        uint selection_group = 0u;
        if ((PC_FLAGS & FLAG_HAS_SELECTION) != 0) {
            selection_group = min((selection_mask[mask_idx >> 2u] >> ((mask_idx & 3u) * 8u)) & 0xFFu, SELECTION_GROUP_MAX);
        }
        bool is_committed = selection_group > 0u;
        bool is_preview = false;
        if ((PC_FLAGS & FLAG_HAS_PREVIEW) != 0) {
            bool in_preview = ((preview_selection_mask[mask_idx >> 2u] >> ((mask_idx & 3u) * 8u)) & 0xFFu) != 0u;
            bool add_preview = (PC_FLAGS & FLAG_PREVIEW_ADD) != 0;
            is_preview = (in_preview && !is_committed && add_preview) ||
                         (in_preview && is_committed && !add_preview);
        }
        if (is_preview) {
            color = mix(color, selection_colors[SELECTION_PREVIEW_COLOR_INDEX].xyz, SELECTION_PREVIEW_BLEND);
            diameter_px = clamp(max(diameter_px + 2.0, diameter_px * SELECTION_PREVIEW_SCALE), 1.5, max_size);
        } else if (is_committed) {
            color = mix(color, selection_colors[selection_group].xyz, SELECTION_COMMITTED_BLEND);
            diameter_px = clamp(max(diameter_px + 2.0, diameter_px * SELECTION_COMMITTED_SCALE), 1.5, max_size);
        }
    }

    gl_Position = clip;
    gl_PointSize = diameter_px;
    v_color = color;
    v_view_depth = view_z_positive;
}
