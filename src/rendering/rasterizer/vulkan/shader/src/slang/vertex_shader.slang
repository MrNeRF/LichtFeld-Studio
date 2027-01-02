#include "config.slang"

#ifndef LFS_REVEAL
#define LFS_REVEAL 0
#endif

// Custom effect hosts (user shaders) build on the reveal variants and evaluate
// the bound effect once per projected element.
#ifndef LFS_CUSTOM_EFFECT
#define LFS_CUSTOM_EFFECT 0
#endif

import utils;
import spherical_harmonics;
#include "reveal_stages.inc"
#if LFS_CUSTOM_EFFECT
#ifndef NO_MAIN
import lfs;
#endif
#include "custom_effect_layout.inc"
#endif

#define LFS_COLOR_INLINE
#define LFS_COLOR_VEC3 float3
#define LFS_COLOR_UINT uint
#define LFS_COLOR_MIX lerp
#include "display_color.inc"


#ifndef LFS_3DGUT_PROJECTION
#define LFS_3DGUT_PROJECTION 0
#endif

// Survivor-list projection (HiGS viewer path): dispatched indirectly over the
// compact survivor list emitted by cull_splats.slang instead of all N splats.
// Outputs are written at wave-appended compact slots, so every per-splat
// output buffer is sized by visible capacity, the depth-sort input is appended
// directly (no visible-flag/prefix/compact passes, no sentinel pre-fill), and
// the sorted ids ARE slots.
#ifndef LFS_PROJECTION_SURVIVORS
#define LFS_PROJECTION_SURVIVORS 0
#endif

// Canonical quantized LOD pool inputs (lod_pool_quant.hpp): xyz stays f32;
// sh0/rotation/log-scale are packed f16, opacity f16 two-per-uint, shN s8
// per swizzled-slot component with per-page band scales from page_frames.
#ifndef LFS_QUANT_POOL
#define LFS_QUANT_POOL 0
#endif

// Standalone PLY/SOG SH rest: IEEE f16 float4-swizzle (same topology as fp32,
// half the bytes). Mutually exclusive with LFS_QUANT_POOL / LFS_SHN_Q16.
#ifndef LFS_SHN_F16
#define LFS_SHN_F16 0
#endif

// Training-viewport exportable SH rest: pad-dropped q16 + per-256 float2
// bounds. Mutually exclusive with LFS_QUANT_POOL / LFS_SHN_F16.
#ifndef LFS_SHN_Q16
#define LFS_SHN_Q16 0
#endif


struct Gaussian_3D : IDifferentiable
{
    float3 xyz_ws;
    SpherHarmCoeffs sh_coeffs;
    float4 rotations;
    float3 scales;
    float opacities;
};

Gaussian_3D load_gaussian(
    int32_t g_idx,
    StructuredBuffer<float> xyz_ws,
    StructuredBuffer<float4> sh_coeffs,
    StructuredBuffer<float4> rotations,
    StructuredBuffer<float4> scales_opacs,
    uint active_sh
) {
    float3 g_xyz_ws = read_t3_float3(g_idx, xyz_ws);

    SpherHarmCoeffs g_sh_coeffs = read_spherical_harmonics_coeffs(g_idx, sh_coeffs, active_sh);

    float4 g_rotations = rotations[g_idx];
    float4 g_scales_opacs = scales_opacs[g_idx];
    float3 g_scales = g_scales_opacs.xyz;
    float g_opacities = g_scales_opacs.w;

    return { g_xyz_ws, g_sh_coeffs, g_rotations, g_scales, g_opacities };
}

Gaussian_3D load_gaussian_split(
    int32_t g_idx,
    StructuredBuffer<float> xyz_ws,
    StructuredBuffer<float> sh0,
#if LFS_SHN_F16
    uint64_t shN_address,
#elif LFS_SHN_Q16
    uint64_t shN_address,
    StructuredBuffer<float2> shN_bounds,
#else
    StructuredBuffer<float4> shN,
#endif
    StructuredBuffer<float4> rotations,
    StructuredBuffer<float> scaling_raw,
    StructuredBuffer<float> opacity_raw,
    uint lod_flags,
    uint active_sh,
    uint shN_layout_slots
) {
    float3 g_xyz_ws = read_t3_float3(g_idx, xyz_ws);
#if LFS_SHN_F16
    SpherHarmCoeffs g_sh_coeffs = read_spherical_harmonics_coeffs_split_f16(
        g_idx, sh0, shN_address, active_sh, shN_layout_slots);
#elif LFS_SHN_Q16
    // shN_layout_slots carries n_cells (pad-dropped u16 cells per primitive)
    // on the q16 path (host sets uniforms.shN_layout_slots = n_cells).
    SpherHarmCoeffs g_sh_coeffs = read_spherical_harmonics_coeffs_split_q16(
        g_idx, sh0, shN_address, shN_bounds, active_sh, shN_layout_slots);
#else
    SpherHarmCoeffs g_sh_coeffs = read_spherical_harmonics_coeffs_split(
        g_idx, sh0, shN, active_sh, shN_layout_slots);
#endif
    float4 g_rotations = rotations[g_idx];
    // Matches CUDA reference: clamp raw log-scale before activation so a
    // single broken splat cannot blow up into a screen-spanning haze floater
    // (exp(50) would otherwise overflow fp32 and the splat would dominate
    // every tile it touches).
    float3 g_raw_scaling = read_t3_float3(g_idx, scaling_raw);
    g_raw_scaling = min(g_raw_scaling, float3(MAX_RAW_SCALE));
    float3 g_scales = exp(g_raw_scaling);
    const bool lod_opacity_encoded = (lod_flags & 4u) != 0u;
    float g_opacities = lod_opacity_encoded
        ? max(opacity_raw[g_idx], 0.0f)
        : sigmoid_activation(opacity_raw[g_idx]);
    if (lod_opacity_encoded && g_opacities > 1.0f) {
        // Spark stores high-opacity LOD nodes in the compact 1..2 range, then
        // maps them back to the 1..5 LOD kernel range in the shader.
        g_opacities = min(g_opacities * 4.0f - 3.0f, 5.0f);
    }

    return { g_xyz_ws, g_sh_coeffs, g_rotations, g_scales, g_opacities };
}

Gaussian_3D load_gaussian_split_quant(
    int32_t g_idx,
    StructuredBuffer<float> xyz_ws,
    StructuredBuffer<uint2> sh0_q,
    StructuredBuffer<uint> shN_q,
    StructuredBuffer<uint2> rotations_q,
    StructuredBuffer<uint2> scaling_q,
    StructuredBuffer<uint> opacity_q,
    StructuredBuffer<float4> page_frames,
    uint page_splats,
    uint lod_flags,
    uint active_sh,
    uint shN_layout_slots
) {
    float3 g_xyz_ws = read_t3_float3(g_idx, xyz_ws);

    const uint page = page_splats > 0u ? uint(g_idx) / page_splats : 0u;
    // PageFrame float4[0] = per-band SH |max| scales.
    const float4 frame0 = page_frames[page * 4u];
    SpherHarmCoeffs g_sh_coeffs = read_spherical_harmonics_coeffs_split_quant(
        g_idx, sh0_q, shN_q, frame0.xyz, active_sh, shN_layout_slots);

    // Same component order as the fp32 pool: (w, x, y, z) per splat.
    const uint2 rq = rotations_q[g_idx];
    float4 g_rotations = float4(f16tof32(rq.x & 0xFFFFu), f16tof32(rq.x >> 16),
                                f16tof32(rq.y & 0xFFFFu), f16tof32(rq.y >> 16));

    const uint2 sq = scaling_q[g_idx];
    float3 g_raw_scaling = float3(f16tof32(sq.x & 0xFFFFu), f16tof32(sq.x >> 16),
                                  f16tof32(sq.y & 0xFFFFu));
    g_raw_scaling = min(g_raw_scaling, float3(MAX_RAW_SCALE));
    float3 g_scales = exp(g_raw_scaling);

    const uint opacity_word = opacity_q[uint(g_idx) >> 1];
    const float opacity_raw_value =
        f16tof32((uint(g_idx) & 1u) != 0u ? (opacity_word >> 16) : (opacity_word & 0xFFFFu));
    const bool lod_opacity_encoded = (lod_flags & 4u) != 0u;
    float g_opacities = lod_opacity_encoded
        ? max(opacity_raw_value, 0.0f)
        : sigmoid_activation(opacity_raw_value);
    if (lod_opacity_encoded && g_opacities > 1.0f) {
        g_opacities = min(g_opacities * 4.0f - 3.0f, 5.0f);
    }

    return { g_xyz_ws, g_sh_coeffs, g_rotations, g_scales, g_opacities };
}

[ForceInline]
Gaussian_3D load_zero_gaussian() {
    float3 g_xyz_ws = float3(0);
    float4 g_rotations = float4(1, 0, 0, 0);
    float3 g_scales = float3(1, 1, 1);
    float g_opacities = 0.0;
    float3 z = float3(0);
    SpherHarmCoeffs g_sh_coeffs = { z, z,z,z, z,z,z,z,z, z,z,z,z,z,z,z };
    return { g_xyz_ws, g_sh_coeffs, g_rotations, g_scales, g_opacities };
}

[ForceInline]
float3 lod_debug_color(uint lod_level) {
    const uint palette_index = lod_level % 5u;
    if (palette_index == 0u) return float3(1.0, 0.0, 0.0);
    if (palette_index == 1u) return float3(0.0, 1.0, 0.0);
    if (palette_index == 2u) return float3(0.0, 0.0, 1.0);
    if (palette_index == 3u) return float3(1.0, 1.0, 0.0);
    return float3(1.0, 0.0, 1.0);
}

// Crop/ellipsoid/view-box/node culls and overlay flag classification, shared
// between the position-only cull prepass (cull_splats.slang) and the survivor
// projection. Single source of truth: the cull pass rejects a splat only if
// this exact logic would reject it in projection too.
struct SplatActiveState {
    bool active;
    uint overlay_flags;
    float3 mean_ws;
    uint model_transform_base;
    bool model_transform_enabled;
#if LFS_CUSTOM_EFFECT
    int node_idx;
#endif
};
// crop_flags must already be loaded; callers gate on the enable bit before
// any transform/min/max loads (and skip whole slot groups when none are active).
[ForceInline]
void apply_crop_box_filter(
    StructuredBuffer<float4> overlay_params,
    uint flags_idx,
    float4 crop_flags,
    int node_idx,
    float3 mean_ws,
    inout bool active,
    inout uint overlay_flags)
{
    if (!active) return;
    if (!overlay_enabled(crop_flags.x)) return;

    int parent_node_idx = overlay_int(crop_flags.w);
    bool applies = parent_node_idx < 0 || node_idx == parent_node_idx;
    if (!applies) return;

    float3 local = transform_point_rows(overlay_params, flags_idx + 3u, mean_ws);
    float3 bmin = overlay_params[flags_idx + 1u].xyz;
    float3 bmax = overlay_params[flags_idx + 2u].xyz;
    bool inside = local.x >= bmin.x && local.x <= bmax.x &&
                  local.y >= bmin.y && local.y <= bmax.y &&
                  local.z >= bmin.z && local.z <= bmax.z;
    bool outside = inside == overlay_enabled(crop_flags.y);
    if (outside) {
        overlay_flags |= OVERLAY_FLAG_NONSELECTABLE;
        if (overlay_enabled(crop_flags.z)) {
            overlay_flags |= OVERLAY_FLAG_DIM;
        } else {
            active = false;
        }
    }
}

// ellipsoid_flags must already be loaded; enable is checked before radii/transform.
[ForceInline]
void apply_ellipsoid_filter(
    StructuredBuffer<float4> overlay_params,
    uint flags_idx,
    float4 ellipsoid_flags,
    int node_idx,
    float3 mean_ws,
    inout bool active,
    inout uint overlay_flags)
{
    if (!active) return;
    if (!overlay_enabled(ellipsoid_flags.x)) return;

    int parent_node_idx = overlay_int(ellipsoid_flags.w);
    bool applies = parent_node_idx < 0 || node_idx == parent_node_idx;
    if (!applies) return;

    float3 local = transform_point_rows(overlay_params, flags_idx + 2u, mean_ws);
    float3 radii = max(abs(overlay_params[flags_idx + 1u].xyz), float3(1e-8f));
    float norm = (local.x * local.x) / (radii.x * radii.x) +
                 (local.y * local.y) / (radii.y * radii.y) +
                 (local.z * local.z) / (radii.z * radii.z);
    bool inside = norm <= 1.0f;
    bool outside = inside == overlay_enabled(ellipsoid_flags.y);
    if (outside) {
        overlay_flags |= OVERLAY_FLAG_NONSELECTABLE;
        if (overlay_enabled(ellipsoid_flags.z)) {
            overlay_flags |= OVERLAY_FLAG_DIM;
        } else {
            active = false;
        }
    }
}

// polygon_flags must already be loaded. Inside means |z| <= half_depth and the
// even-odd rule over the outline, the same test as soft_crop_by_polygon.
[ForceInline]
void apply_crop_polygon_filter(
    StructuredBuffer<float4> overlay_params,
    uint flags_idx,
    float4 polygon_flags,
    int node_idx,
    float3 mean_ws,
    inout bool active,
    inout uint overlay_flags)
{
    if (!active) return;
    if (!overlay_enabled(polygon_flags.x)) return;

    int parent_node_idx = overlay_int(polygon_flags.w);
    bool applies = parent_node_idx < 0 || node_idx == parent_node_idx;
    if (!applies) return;

    float3 local = transform_point_rows(overlay_params, flags_idx + OVERLAY_PARAM_CROP_POLYGON_TRANSFORM, mean_ws);
    float4 params = overlay_params[flags_idx + OVERLAY_PARAM_CROP_POLYGON_PARAMS];
    uint count = min(uint(max(overlay_int(params.y), 0)), OVERLAY_PARAM_CROP_POLYGON_MAX_VERTICES);
    bool inside = abs(local.z) <= params.x && count >= 3u;
    if (inside) {
        bool crossing = false;
        float4 last_pair = overlay_params[flags_idx + OVERLAY_PARAM_CROP_POLYGON_VERTICES + (count - 1u) / 2u];
        float2 b = ((count - 1u) & 1u) == 0u ? last_pair.xy : last_pair.zw;
        for (uint i = 0u; i < count; ++i) {
            float4 pair = overlay_params[flags_idx + OVERLAY_PARAM_CROP_POLYGON_VERTICES + i / 2u];
            float2 a = (i & 1u) == 0u ? pair.xy : pair.zw;
            if ((a.y > local.y) != (b.y > local.y) &&
                local.x < (b.x - a.x) * (local.y - a.y) / (b.y - a.y) + a.x) {
                crossing = !crossing;
            }
            b = a;
        }
        inside = crossing;
    }
    bool outside = inside == overlay_enabled(polygon_flags.y);
    if (outside) {
        overlay_flags |= OVERLAY_FLAG_NONSELECTABLE;
        if (overlay_enabled(polygon_flags.z)) {
            overlay_flags |= OVERLAY_FLAG_DIM;
        } else {
            active = false;
        }
    }
}

SplatActiveState compute_splat_active_state(
    uint logical_idx,
    float3 xyz_ws_in,
    uint model_transform_count,
    ByteAddressBuffer transform_indices,
    ByteAddressBuffer node_mask,
    StructuredBuffer<float4> overlay_params,
    StructuredBuffer<float4> model_transforms)
{
    uint overlay_flags = 0;
    bool active = true;
    float4 emphasis_flags = overlay_params[OVERLAY_PARAM_EMPHASIS_FLAGS];
    bool node_data_enabled = overlay_enabled(emphasis_flags.y);
    int node_count = overlay_int(emphasis_flags.z);
    // Without per-splat indices the scene has one model, so every splat is node 0.
    int node_idx = node_data_enabled ? read_int32(transform_indices, logical_idx) : 0;
    int model_transform_idx = clamp(node_idx, 0, int(max(model_transform_count, 1u)) - 1);
    uint model_transform_base = uint(model_transform_idx) * 4u;
    bool model_transform_enabled = model_transform_count > 0u;
    float3 mean_ws = model_transform_enabled
                         ? transform_point_rows(model_transforms, model_transform_base, xyz_ws_in)
                         : xyz_ws_in;

    // Host packs crop boxes densely: primary at CROP_FLAGS, then extras. If the
    // primary enable bit is off, no crop is active — skip the whole 16-slot walk.
    // When extras exist they are contiguous; stop at the first disabled slot.
    {
        float4 crop_flags = overlay_params[OVERLAY_PARAM_CROP_FLAGS];
        if (overlay_enabled(crop_flags.x)) {
            apply_crop_box_filter(overlay_params, OVERLAY_PARAM_CROP_FLAGS, crop_flags,
                                  node_idx, mean_ws,
                                  active, overlay_flags);
            for (uint crop_i = 0u; crop_i < OVERLAY_PARAM_CROP_EXTRA_COUNT; ++crop_i) {
                const uint flags_idx =
                    OVERLAY_PARAM_CROP_EXTRA_BASE + crop_i * OVERLAY_PARAM_CROP_STRIDE;
                float4 extra_flags = overlay_params[flags_idx];
                if (!overlay_enabled(extra_flags.x))
                    break;
                apply_crop_box_filter(overlay_params, flags_idx, extra_flags,
                                      node_idx, mean_ws,
                                      active, overlay_flags);
            }
        }
    }

    {
        float4 ellipsoid_flags = overlay_params[OVERLAY_PARAM_ELLIPSOID_FLAGS];
        if (overlay_enabled(ellipsoid_flags.x)) {
            apply_ellipsoid_filter(overlay_params, OVERLAY_PARAM_ELLIPSOID_FLAGS, ellipsoid_flags,
                                   node_idx, mean_ws,
                                   active, overlay_flags);
            for (uint ellipsoid_i = 0u; ellipsoid_i < OVERLAY_PARAM_ELLIPSOID_EXTRA_COUNT; ++ellipsoid_i) {
                const uint flags_idx =
                    OVERLAY_PARAM_ELLIPSOID_EXTRA_BASE + ellipsoid_i * OVERLAY_PARAM_ELLIPSOID_STRIDE;
                float4 extra_flags = overlay_params[flags_idx];
                if (!overlay_enabled(extra_flags.x))
                    break;
                apply_ellipsoid_filter(overlay_params, flags_idx, extra_flags,
                                       node_idx, mean_ws,
                                       active, overlay_flags);
            }
        }
    }

    // Densely packed like the boxes and ellipsoids: stop at the first disabled slot.
    for (uint polygon_i = 0u; polygon_i < OVERLAY_PARAM_CROP_POLYGON_COUNT; ++polygon_i) {
        const uint flags_idx = OVERLAY_PARAM_CROP_POLYGON_BASE + polygon_i * OVERLAY_PARAM_CROP_POLYGON_STRIDE;
        float4 polygon_flags = overlay_params[flags_idx];
        if (!overlay_enabled(polygon_flags.x))
            break;
        apply_crop_polygon_filter(overlay_params, flags_idx, polygon_flags,
                                  node_idx, mean_ws,
                                  active, overlay_flags);
    }

    float4 view_flags = overlay_params[OVERLAY_PARAM_VIEW_FLAGS];
    if (active && overlay_enabled(view_flags.x)) {
        float3 local = transform_point_rows(overlay_params, OVERLAY_PARAM_VIEW_TRANSFORM, mean_ws);
        float3 vmin = overlay_params[OVERLAY_PARAM_VIEW_MIN].xyz;
        float3 vmax = overlay_params[OVERLAY_PARAM_VIEW_MAX].xyz;
        bool inside = local.x >= vmin.x && local.x <= vmax.x &&
                      local.y >= vmin.y && local.y <= vmax.y &&
                      local.z >= vmin.z && local.z <= vmax.z;
        if (!inside) {
            overlay_flags |= (OVERLAY_FLAG_NONSELECTABLE | OVERLAY_FLAG_DEPTH_REJECTED);
            if (overlay_enabled(view_flags.y)) {
                active = false;
            } else {
                overlay_flags |= OVERLAY_FLAG_DIM;
            }
        }
    }

    if (active && overlay_enabled(emphasis_flags.x) && node_data_enabled && node_idx >= 0 && node_idx < node_count) {
        if ((read_byte(node_mask, uint(node_idx)) & 1u) == 0u) {
            overlay_flags |= (OVERLAY_FLAG_DIM | OVERLAY_FLAG_NONSELECTABLE);
        }
    }

    float4 visibility_flags = overlay_params[OVERLAY_PARAM_VISIBILITY_FLAGS];
    if (active && overlay_enabled(visibility_flags.x) && node_idx >= 0 && node_idx < node_count) {
        if ((read_byte(node_mask, uint(node_idx)) & 2u) == 0u) {
            active = false;
        }
    }

    if (active && overlay_enabled(overlay_params[OVERLAY_PARAM_MARKER_FLAGS].z) &&
        node_idx >= 0 && node_idx < node_count &&
        (overlay_flags & OVERLAY_FLAG_NONSELECTABLE) == 0u &&
        (read_byte(node_mask, uint(node_idx)) & 1u) != 0u) {
        overlay_flags |= OVERLAY_FLAG_OUTLINE_SELECTED;
    }
    SplatActiveState state;
    state.active = active;
    state.overlay_flags = overlay_flags;
    state.mean_ws = mean_ws;
    state.model_transform_base = model_transform_base;
    state.model_transform_enabled = model_transform_enabled;
#if LFS_CUSTOM_EFFECT
    state.node_idx = node_idx;
#endif
    return state;
}

#if LFS_CUSTOM_EFFECT
// The custom bindings of a node's elements in evaluation order (global, the
// node's own, the reveal binding while a reveal is set; LFS_VK_CUSTOM_NONE when
// absent) and the node's object id in .w.
uint4 custom_chain(StructuredBuffer<float4> overlay_params, int node_idx) {
    const uint tail = OVERLAY_PARAM_COUNT;
    const uint4 header = asuint(overlay_params[tail + LFS_VK_CUSTOM_HEADER_SLOT]);
    uint2 object = uint2(LFS_VK_CUSTOM_NONE, LFS_VK_CUSTOM_NONE);
    if (node_idx >= 0 && uint(node_idx) < header.x) {
        const uint objects = tail + LFS_VK_CUSTOM_HEADER_SLOTS + header.y * LFS_VK_CUSTOM_PARAMETER_SLOTS +
                             (header.y + 3u) / 4u;
        object = asuint(overlay_params[objects + uint(node_idx)].xy);
    }
    uint4 chain = uint4(header.z, object.x, header.w, object.y);
    for (uint i = 0u; i < 3u; ++i)
        if (chain[i] >= header.y)
            chain[i] = LFS_VK_CUSTOM_NONE;
    return chain;
}

bool custom_chain_bound(uint4 chain) {
    return any(chain.xyz != LFS_VK_CUSTOM_NONE);
}
#endif

// Orthographic projection is affine: its Jacobian is the same everywhere, so a
// center far outside the image can still own a footprint that reaches into it.
// The center margin applies to the other models only; orthographic footprints
// are culled by their tile rectangle once the covariance is known.
[ForceInline]
bool center_margin_cull_enabled(Camera cam) {
    return cam.model != int(CameraModel::ORTHO);
}

[ForceInline]
bool splat_depth_in_clip_range(
    float shifted_z,
    float depth_offset,
    float clip_near,
    float clip_far,
    bool clip_enabled) {
    if (shifted_z <= NEAR_CLIP || !isfinite(shifted_z)) {
        return false;
    }
    if (clip_enabled) {
        float view_depth = shifted_z - depth_offset;
        if (view_depth < clip_near || view_depth > clip_far) {
            return false;
        }
    }
    return true;
}

// Position-level visibility tests, exact mirrors of the center rejects inside
// project_gaussian_to_camera_model / _gut. The cull prepass must never reject
// a splat the projection would keep — these are the same expressions, so the
// survivor set is a strict superset of the finally-visible set.
[ForceInline]
bool splat_center_potentially_visible(
    float3 mean_ws,
    Camera cam,
    float depth_offset,
    float clip_near,
    float clip_far,
    bool clip_enabled) {
    float3 xyz_vs = project_point(mean_ws, cam);
    return splat_depth_in_clip_range(xyz_vs.z, depth_offset, clip_near, clip_far, clip_enabled) &&
           isfinite(dot(xyz_vs, xyz_vs)) &&
           (!center_margin_cull_enabled(cam) ||
            image_point_in_image_bounds_margin(xyz_vs.xy, cam, 0.2f));
}

[ForceInline]
bool splat_center_potentially_visible_gut(
    float3 mean_ws,
    Camera cam,
    float depth_offset,
    float clip_near,
    float clip_far,
    bool clip_enabled) {
    float3 mean_vs = project_point(mean_ws, cam);
    return splat_depth_in_clip_range(mean_vs.z, depth_offset, clip_near, clip_far, clip_enabled) &&
           isfinite(dot(mean_vs, mean_vs));
}

[Differentiable]
Splat_2D_Vertex project_gaussian_to_camera(Gaussian_3D g, Camera cam, uint active_sh) {
    float3 xyz_vs = project_point(g.xyz_ws, cam);
    if (xyz_vs.z <= NEAR_CLIP) {
        return { float3(0.0), float3(0.0), float3(0.0), float4(0.0), 0.0 };
    }
    xyz_vs.xy -= 0.5;  // pixel offset

    float4x3 mat = transpose(cam.world_view_transform);
    float3 cam_pos = -mul(float3x3(mat), mat[3]);
    float3 dir = float3(normalize(g.xyz_ws - cam_pos));
    float3 rgb = compute_color_from_sh_coeffs(g.sh_coeffs, dir, active_sh);

    float3x3 cov_ws = get_covariance_from_quat_scales(
        safe_quat_normalize(g.rotations), g.scales
    );
    float4 cov_vs = covariance_3d_to_2d(cam, g.xyz_ws, cov_ws, false, false);

    float det = compute_det(cov_vs.xyz);
    float3 inv_cov_vs = compute_inverse(cov_vs.xyz);
    float opac = g.opacities * cov_vs.w;

    return { xyz_vs, rgb, cov_vs.xyz, float4(inv_cov_vs, opac), det };
}

// Declares `dir`, the view direction to a world-space mean rotated back into
// the node's source frame where the SH coefficients live. A macro, so the
// legacy projection functions compile exactly as before.
#define LFS_SOURCE_VIEW_DIRECTION(mean_ws, cam, model_transform_rows, model_transform_base, model_transform_enabled) \
    float3 dir = view_direction_to_point(mean_ws, cam); \
    if (model_transform_enabled) { \
        float3 r0, r1, r2; \
        if (extract_rotation_rows(model_transform_rows, model_transform_base, r0, r1, r2)) { \
            dir = transpose_mul_rows(r0, r1, r2, dir); \
        } \
    }

Splat_2D_Vertex project_gaussian_to_camera_model(
    Gaussian_3D g,
    Camera cam,
    uint active_sh,
    float3 mean_ws,
    StructuredBuffer<float4> model_transform_rows,
    uint model_transform_base,
    bool model_transform_enabled,
    bool mip_filter,
    bool spark_rad_opacity_path,
    bool standard_portal,
    float depth_offset,
    float clip_near,
    float clip_far,
    bool clip_enabled) {
    float3 xyz_vs = project_point(mean_ws, cam);
    // Reject behind-camera, out-of-clip-range, non-finite, and far off-screen means. The EWA
    // projection Jacobian degenerates as the mean moves outside the frustum
    // and produces needle-like splats that streak across the visible tiles.
    // CUDA reference uses clip_xy=1.4 (20% margin). Orthographic footprints
    // skip the center margin and are culled by their tile rectangle instead.
    if (!splat_depth_in_clip_range(xyz_vs.z, depth_offset, clip_near, clip_far, clip_enabled) ||
        !isfinite(dot(xyz_vs, xyz_vs)) ||
        (!standard_portal && center_margin_cull_enabled(cam) &&
         !image_point_in_image_bounds_margin(xyz_vs.xy, cam, 0.2f))) {
        return { float3(0.0), float3(0.0), float3(0.0), float4(0.0), 0.0 };
    }
    xyz_vs.xy -= 0.5;  // pixel offset

    LFS_SOURCE_VIEW_DIRECTION(mean_ws, cam, model_transform_rows, model_transform_base, model_transform_enabled)
    float3 rgb = compute_color_from_sh_coeffs(g.sh_coeffs, dir, active_sh);

    float3x3 cov_ws = get_covariance_from_quat_scales(
        safe_quat_normalize(g.rotations), g.scales
    );
    if (model_transform_enabled) {
        cov_ws = transform_covariance_rows(model_transform_rows, model_transform_base, cov_ws);
    }
    float4 cov_vs = standard_portal
        ? covariance_3d_to_2d_portal(cam, mean_ws, cov_ws, mip_filter)
        : covariance_3d_to_2d(cam, mean_ws, cov_ws, mip_filter, spark_rad_opacity_path);
    float opac = g.opacities * cov_vs.w;
    float3 cov_projected = standard_portal ? clamp_covariance_2d_portal(cov_vs.xyz, cam)
                                         : clamp_covariance_2d_extent(cov_vs.xyz, opac);
    float det = compute_det(cov_projected);
    float3 inv_cov_vs = compute_inverse(cov_projected);

    return { xyz_vs, rgb, cov_projected, float4(inv_cov_vs, opac), det };
}

[ForceInline]
float3 rotation_column(float3x3 rotation, uint column) {
    if (column == 0u)
        return float3(rotation[0][0], rotation[1][0], rotation[2][0]);
    if (column == 1u)
        return float3(rotation[0][1], rotation[1][1], rotation[2][1]);
    return float3(rotation[0][2], rotation[1][2], rotation[2][2]);
}

[ForceInline]
bool valid_gut_image_point(float3 projected, Camera cam) {
    // An affine orthographic projection has no singularity at the eye plane or
    // off screen: every finite sigma point yields the exact mean and covariance.
    if (!center_margin_cull_enabled(cam))
        return isfinite(dot(projected, projected));
    return projected.z > 0.0f &&
           isfinite(dot(projected, projected)) &&
           image_point_in_image_bounds_margin(projected.xy, cam, 0.1f);
}

// Front-to-back sort key, non-negative so its float-as-uint order is monotonic.
// Orthographic rays are parallel: order follows the axial depth alone, and the
// eye setback keeps that shifted view z positive for every surviving splat.
[ForceInline]
float splat_sort_metric(float3 mean_ws, float view_z, Camera cam) {
    if (cam.model == int(CameraModel::ORTHO))
        return view_z;
    float3 sort_delta = mean_ws - camera_origin_ws(cam);
    return dot(sort_delta, sort_delta);
}

Splat_2D_Vertex project_gaussian_to_camera_gut(
    Gaussian_3D g,
    Camera cam,
    uint active_sh,
    float3 mean_ws,
    StructuredBuffer<float4> model_transform_rows,
    uint model_transform_base,
    bool model_transform_enabled,
    bool mip_filter,
    float depth_offset,
    float clip_near,
    float clip_far,
    bool clip_enabled) {
    float3 mean_vs = project_point(mean_ws, cam);
    if (!splat_depth_in_clip_range(mean_vs.z, depth_offset, clip_near, clip_far, clip_enabled) ||
        !isfinite(dot(mean_vs, mean_vs))) {
        return { float3(0.0), float3(0.0), float3(0.0), float4(0.0), 0.0 };
    }

    static const uint D = 3u;
    static const uint NUM_SIGMA_POINTS = 7u;
    static const float UT_ALPHA = 0.1f;
    static const float UT_BETA = 2.0f;
    static const float UT_KAPPA = 0.0f;
    float lambda = UT_ALPHA * UT_ALPHA * (float(D) + UT_KAPPA) - float(D);
    float sigma_scale = sqrt(float(D) + lambda);
    float weight_mean_0 = lambda / (float(D) + lambda);
    float weight_cov_0 = weight_mean_0 + (1.0f - UT_ALPHA * UT_ALPHA + UT_BETA);
    float weight_sigma = 1.0f / (2.0f * (float(D) + lambda));

    // 3DGUT uses the unscented transform for screen-space binning; final alpha
    // is evaluated against the pixel ray in the raster shader.
    float3x3 rotation = quat_to_rotmat(safe_quat_normalize(g.rotations));
#if LFS_REVEAL
    float3 original_mean = model_transform_enabled
        ? transform_point_rows(model_transform_rows, model_transform_base, g.xyz_ws) : g.xyz_ws;
    float3 reveal_offset = mean_ws - original_mean;
#endif
    float3 sigma_points[NUM_SIGMA_POINTS];
    sigma_points[0] = mean_ws;
    for (uint i = 0u; i < D; ++i) {
        float scale_i = i == 0u ? g.scales.x : (i == 1u ? g.scales.y : g.scales.z);
        float3 delta = sigma_scale * scale_i * rotation_column(rotation, i);
        float3 source_plus = g.xyz_ws + delta;
        float3 source_minus = g.xyz_ws - delta;
        sigma_points[1u + i] = model_transform_enabled
                                    ? transform_point_rows(model_transform_rows, model_transform_base, source_plus)
                                    : source_plus;
#if LFS_REVEAL
        sigma_points[1u + i] += reveal_offset;
#endif
        sigma_points[1u + D + i] = model_transform_enabled
                                        ? transform_point_rows(model_transform_rows, model_transform_base, source_minus)
                                        : source_minus;
#if LFS_REVEAL
        sigma_points[1u + D + i] += reveal_offset;
#endif
    }

    float2 image_points[NUM_SIGMA_POINTS];
    for (uint i = 0u; i < NUM_SIGMA_POINTS; ++i) {
        float3 projected = project_point(sigma_points[i], cam);
        if (!valid_gut_image_point(projected, cam)) {
            return { float3(0.0), float3(0.0), float3(0.0), float4(0.0), 0.0 };
        }
        image_points[i] = projected.xy;
    }

    unwrap_image_points_x(image_points, cam);

    float2 mean2d = float2(0.0);
    for (uint i = 0u; i < NUM_SIGMA_POINTS; ++i) {
        float weight = i == 0u ? weight_mean_0 : weight_sigma;
        mean2d += weight * image_points[i];
    }
    float2 covariance_mean2d = mean2d;
    if (is_equirectangular_camera(cam)) {
        mean2d.x = wrap_image_x(mean2d.x, cam);
    }

    float3 cov2d = float3(0.0);
    for (uint i = 0u; i < NUM_SIGMA_POINTS; ++i) {
        float2 d = image_points[i] - covariance_mean2d;
        float weight = i == 0u ? weight_cov_0 : weight_sigma;
        cov2d += weight * float3(d.x * d.x, d.x * d.y, d.y * d.y);
    }

    float4 cov_vs = add_blur_to_covariance2d(cov2d, mip_filter, false);
    float det = compute_det(cov_vs.xyz);
    if (!isfinite(det) || det <= 0.0f) {
        return { float3(0.0), float3(0.0), float3(0.0), float4(0.0), 0.0 };
    }

    LFS_SOURCE_VIEW_DIRECTION(mean_ws, cam, model_transform_rows, model_transform_base, model_transform_enabled)
    float3 rgb = compute_color_from_sh_coeffs(g.sh_coeffs, dir, active_sh);
    float3 inv_cov_vs = compute_inverse(cov_vs.xyz);
    float opac = g.opacities * cov_vs.w;
    float3 xyz_vs = float3(mean2d - 0.5f, mean_vs.z);

    return { xyz_vs, rgb, cov_vs.xyz, float4(inv_cov_vs, opac), det };
}

// Ray-Quad tile bounds (pinhole). The raster accepts a pixel only when its ray
// has q <= k^2 (k = extend_from_opacity) at a closest point farther than NEAR_CLIP,
// and that point lies in E' = {X : (X-mu)^T Sigma^-1 (X-mu) <= k^2, X.z >= zn} (zn below).
// So the screen footprint is the projection of E', bounded exactly here:
//  - E' in front of the eye with mu_z^2 > k^2 Sigma_zz: the silhouette is the
//    ellipse of the dual conic C* = k^2 Sigma - mu mu^T (stored as a 2D
//    covariance, so count and emission use it as is);
//  - otherwise (crossing the camera plane or containing the eye): the bounding
//    box of x/z and y/z over E', from the tangent planes through the eye and the
//    cap ellipse at z = NEAR_CLIP, clipped to the image and stored as the
//    enclosing axis-aligned ellipse.
// No center-depth cull and no 1024 px clamp; the 3DGUT projection above is used
// for every other camera model.
Splat_2D_Vertex project_gaussian_to_camera_rayquad(
    Gaussian_3D g,
    Camera cam,
    uint active_sh,
    float3 mean_ws,
    StructuredBuffer<float4> model_transform_rows,
    uint model_transform_base,
    bool model_transform_enabled,
    float depth_offset,
    float clip_near,
    float clip_far,
    bool clip_enabled) {
    const Splat_2D_Vertex none = { float3(0.0), float3(0.0), float3(0.0), float4(0.0), 0.0 };
    const float3 mu = geom_transform_points(mean_ws, cam.world_view_transform);
    if (!isfinite(dot(mu, mu)))
        return none;
    const float extend = extend_from_opacity(g.opacities);
    const float k2 = extend * extend;
    float3x3 cov_ws = get_covariance_from_quat_scales(safe_quat_normalize(g.rotations), g.scales);
    if (model_transform_enabled)
        cov_ws = transform_covariance_rows(model_transform_rows, model_transform_base, cov_ws);
    const float3x3 R = (float3x3)cam.world_view_transform;
    const float3x3 S = mul(R, mul(cov_ws, transpose(R)));
    const float szz = S[2][2];
    if (!(szz > 0.0f) || !isfinite(k2))
        return none;

    // Cheap frustum reject: the k-level ellipsoid lies inside a sphere of radius
    // extend * sqrt(trace S) (>= extend * the largest sigma) around mu.
    const float rad = 1.02f * extend * sqrt(max(S[0][0] + S[1][1] + szz, 0.0f)) + 1.0e-6f;
    const float2 tan_lo = -float2(cam.cx, cam.cy) / float2(cam.fx, cam.fy);
    const float2 tan_hi = float2(float(cam.W) - cam.cx, float(cam.H) - cam.cy) / float2(cam.fx, cam.fy);
    if ((mu.x - tan_lo.x * mu.z) < -rad * sqrt(1.0f + tan_lo.x * tan_lo.x) ||
        (tan_hi.x * mu.z - mu.x) < -rad * sqrt(1.0f + tan_hi.x * tan_hi.x) ||
        (mu.y - tan_lo.y * mu.z) < -rad * sqrt(1.0f + tan_lo.y * tan_lo.y) ||
        (tan_hi.y * mu.z - mu.y) < -rad * sqrt(1.0f + tan_hi.y * tan_hi.y))
        return none;

    // The raster limits the hit *distance* (> NEAR_CLIP); inside the image that
    // allows hit depths down to NEAR_CLIP * cos(corner angle).
    const float tan_x = max(cam.cx, float(cam.W) - cam.cx) / cam.fx;
    const float tan_y = max(cam.cy, float(cam.H) - cam.cy) / cam.fy;
    // The viewer's near/far planes act as hit distances here (see evaluate_rayquad_splat).
    const float near_d = max(NEAR_CLIP, clip_enabled ? clip_near : 0.0f);
    const float far_d = clip_enabled ? clip_far : 1.0e30f;
    const float zn = 0.99f * near_d / sqrt(1.0f + tan_x * tan_x + tan_y * tan_y);
    const float half_depth = sqrt(k2 * szz);
    if (mu.z + half_depth <= zn || length(mu) - rad > far_d)
        return none;

    const float2 f = float2(cam.fx, cam.fy);
    const float2 c_px = float2(cam.cx, cam.cy);
    float2 center_px;
    float3 cov_px;  // (xx, xy, yy) of the k-level footprint, pixels^2
    const float lam = mu.z * mu.z - k2 * szz;
    if (mu.z > 0.0f && lam > 1.0e-6f * mu.z * mu.z) {
        // Silhouette ellipse. Center c_a = (mu_a mu_z - k^2 S_az) / lam; shape
        // Sh_ab = k^2 [u_a^T S u_b - k^2 (S_ab S_zz - S_az S_bz)] / lam^2 with
        // u_a = mu_z e_a - mu_a e_z (no cancellation for distant splats).
        const float2 s_az = float2(S[0][2], S[1][2]);
        const float2 cn = (mu.xy * mu.z - k2 * s_az) / lam;
        const float3 u0 = float3(mu.z, 0.0f, -mu.x);
        const float3 u1 = float3(0.0f, mu.z, -mu.y);
        const float3 su0 = mul(S, u0);
        const float3 su1 = mul(S, u1);
        const float inv_l2 = k2 / (lam * lam);
        float3 sh = float3(dot(u0, su0) - k2 * (S[0][0] * szz - s_az.x * s_az.x),
                           dot(u0, su1) - k2 * (S[0][1] * szz - s_az.x * s_az.y),
                           dot(u1, su1) - k2 * (S[1][1] * szz - s_az.y * s_az.y)) * inv_l2;
        center_px = f * cn + c_px;
        // Pixel units, padded by 2% plus a quarter pixel^2 against rounding.
        cov_px = float3(f.x * f.x * sh.x, f.x * f.y * sh.y, f.y * f.y * sh.z) * 1.02f + float3(0.25f, 0.0f, 0.25f);
    } else {
        // Bounding box of x/z (axis 0) and y/z (axis 1) over E'.
        float2 lo = float2(1.0e30f);
        float2 hi = float2(-1.0e30f);
        bool2 found = bool2(false, false);
        for (uint a = 0u; a < 2u; ++a) {
            const float mua = a == 0u ? mu.x : mu.y;
            const float saa = a == 0u ? S[0][0] : S[1][1];
            const float saz = a == 0u ? S[0][2] : S[1][2];
            // Tangent planes x_a = r z through the eye: (C*aa) - 2 r (C*az) + r^2 (C*zz) = 0.
            const float qa = k2 * szz - mu.z * mu.z;
            const float qb = k2 * saz - mua * mu.z;
            const float qc = k2 * saa - mua * mua;
            const float disc = qb * qb - qa * qc;
            if (disc >= 0.0f) {
                const float sq = sqrt(disc);
                const float qq = qb + (qb >= 0.0f ? sq : -sq);
                for (uint r_i = 0u; r_i < 2u; ++r_i) {
                    const float r = r_i == 0u ? qq / qa : qc / qq;
                    if (!isfinite(r))
                        continue;
                    const float3 n = a == 0u ? float3(1.0f, 0.0f, -r) : float3(0.0f, 1.0f, -r);
                    const float3 sn = mul(S, n);
                    const float nsn = dot(n, sn);
                    if (!(nsn > 0.0f))
                        continue;
                    const float side = dot(n, mu) >= 0.0f ? -1.0f : 1.0f;
                    const float tz = mu.z + side * sqrt(k2 / nsn) * sn.z;
                    if (tz >= zn) {
                        lo[a] = min(lo[a], r);
                        hi[a] = max(hi[a], r);
                        found[a] = true;
                    }
                }
            }
        }
        // Cap ellipse E cut by z = zn.
        const float dz = zn - mu.z;
        const float r2 = k2 - dz * dz / szz;
        if (r2 > 0.0f) {
            const float2 s_az = float2(S[0][2], S[1][2]);
            const float2 cc = mu.xy + s_az * (dz / szz);
            const float2 sd = float2(S[0][0] - s_az.x * s_az.x / szz, S[1][1] - s_az.y * s_az.y / szz);
            const float2 h = sqrt(max(r2 * sd, float2(0.0f)));
            lo = min(lo, (cc - h) / zn);
            hi = max(hi, (cc + h) / zn);
            found = bool2(true, true);
        }
        const float2 img_lo = float2(-float(TILE_WIDTH), -float(TILE_HEIGHT));
        const float2 img_hi = float2(float(cam.W + TILE_WIDTH), float(cam.H + TILE_HEIGHT));
        float2 box_lo = found.x && found.y ? f * lo + c_px - 1.0f : img_lo;
        float2 box_hi = found.x && found.y ? f * hi + c_px + 1.0f : img_hi;
        box_lo = clamp(box_lo, img_lo, img_hi);
        box_hi = clamp(box_hi, img_lo, img_hi);
        if (any(box_hi <= box_lo))
            return none;
        center_px = 0.5f * (box_lo + box_hi);
        // The axis-aligned ellipse with semi-axes sqrt(2) h encloses the box.
        const float2 hb = 0.5f * (box_hi - box_lo);
        cov_px = float3(2.0f * hb.x * hb.x, 0.0f, 2.0f * hb.y * hb.y);
    }
    if (!isfinite(dot(cov_px, cov_px)) || !isfinite(dot(center_px, center_px)))
        return none;
    // Stored like a 2D Gaussian whose extend-level ellipse is the footprint.
    const float3 cov_vs = cov_px / k2;
    const float det = compute_det(cov_vs);
    if (!(det > 0.0f))
        return none;

    LFS_SOURCE_VIEW_DIRECTION(mean_ws, cam, model_transform_rows, model_transform_base, model_transform_enabled)
    const float3 rgb = compute_color_from_sh_coeffs(g.sh_coeffs, dir, active_sh);
    // Depth is only a placeholder that passes the center-depth range test in
    // main(); the raster writes per-pixel t.
    const float z_lo = max(2.0f * NEAR_CLIP, clip_enabled ? clip_near + depth_offset : 0.0f);
    const float z_hi = clip_enabled ? max(clip_far + depth_offset, z_lo) : 1.0e30f;
    const float3 xyz_vs = float3(center_px - 0.5f, clamp(mu.z, z_lo, z_hi));
    return { xyz_vs, rgb, cov_vs, float4(compute_inverse(cov_vs), g.opacities), det };
}


rectangle get_rectangle_tile_space(
    float2 ndc_xy,
    float2 radii,
    uint grid_height,
    uint grid_width) {

    rectangle rect_tile_space;

    rect_tile_space.min_x = uint16_t(floor(clamp((ndc_xy.x - radii.x) / TILE_WIDTH, 0, grid_width)));
    rect_tile_space.min_y = uint16_t(floor(clamp((ndc_xy.y - radii.y) / TILE_HEIGHT, 0, grid_height)));
    rect_tile_space.max_x = uint16_t(ceil(clamp((ndc_xy.x + radii.x) / TILE_WIDTH, 0, grid_width)));
    rect_tile_space.max_y = uint16_t(ceil(clamp((ndc_xy.y + radii.y) / TILE_HEIGHT, 0, grid_height)));

    return rect_tile_space;
}

rectangle get_wrapped_rectangle_tile_space(
    float2 ndc_xy,
    float2 radii,
    uint grid_height,
    uint grid_width) {

    rectangle rect_tile_space;

    rect_tile_space.min_x = 0;
    rect_tile_space.min_y = uint16_t(floor(clamp((ndc_xy.y - radii.y) / TILE_HEIGHT, 0, grid_height)));
    rect_tile_space.max_x = 0;
    rect_tile_space.max_y = uint16_t(ceil(clamp((ndc_xy.y + radii.y) / TILE_HEIGHT, 0, grid_height)));

    if (grid_width == 0u || rect_tile_space.min_y >= rect_tile_space.max_y)
        return rect_tile_space;

    int tile_width_i = int(grid_width);
    int x0 = int(floor((ndc_xy.x - radii.x) / TILE_WIDTH));
    int x1 = int(ceil((ndc_xy.x + radii.x) / TILE_WIDTH));
    int span_x = x1 - x0;
    if (span_x <= 0)
        return rect_tile_space;

    if (span_x >= tile_width_i) {
        rect_tile_space.min_x = 0;
        rect_tile_space.max_x = uint16_t(grid_width);
        return rect_tile_space;
    }

    int start = x0 % tile_width_i;
    if (start < 0)
        start += tile_width_i;

    rect_tile_space.min_x = uint16_t(start);
    rect_tile_space.max_x = uint16_t(start + span_x);

    return rect_tile_space;
}


// #define EARLY_RETURN_ON_ZERO_GRAD 0
#define EARLY_RETURN_ON_ZERO_GRAD 0


#ifndef NO_MAIN

#if EXPORT_MODE == EXPORT_MODE_VULKAN_FORWARD

// Input buffers
layout(binding=0) StructuredBuffer<float> xyz_ws;  // 3
#if LFS_QUANT_POOL
layout(binding=1) StructuredBuffer<uint2> sh0;  // f16x3 + pad
layout(binding=2) StructuredBuffer<uint> shN;  // s8x4 per swizzled slot
layout(binding=3) StructuredBuffer<uint2> rotations;  // f16x4 (w,x,y,z)
layout(binding=4) StructuredBuffer<uint2> scaling_raw;  // log f16x3 + pad
layout(binding=5) StructuredBuffer<uint> opacity_raw;  // f16, 2 splats per uint
#elif LFS_SHN_F16
layout(binding=1) StructuredBuffer<float> sh0;  // 1*3 fp32 DC
// shN is uniforms.shN_address (PhysicalStorageBuffer64); binding 2 is unused.
layout(binding=3) StructuredBuffer<float4> rotations;  // 4
layout(binding=4) StructuredBuffer<float> scaling_raw;  // 3
layout(binding=5) StructuredBuffer<float> opacity_raw;  // 1
#elif LFS_SHN_Q16
layout(binding=1) StructuredBuffer<float> sh0;  // 1*3 fp32 DC
// shN is uniforms.shN_address (PhysicalStorageBuffer64); binding 2 is unused.
layout(binding=3) StructuredBuffer<float4> rotations;  // 4
layout(binding=4) StructuredBuffer<float> scaling_raw;  // 3
layout(binding=5) StructuredBuffer<float> opacity_raw;  // 1
#else
layout(binding=1) StructuredBuffer<float> sh0;  // 1*3
layout(binding=2) StructuredBuffer<float4> shN;  // rest-only 15*3
layout(binding=3) StructuredBuffer<float4> rotations;  // 4
layout(binding=4) StructuredBuffer<float> scaling_raw;  // 3
layout(binding=5) StructuredBuffer<float> opacity_raw;  // 1
#endif

// Output buffers
#if !LFS_PROJECTION_SURVIVORS
// The macro chain derives coverage from the rect + ellipse; tiles_touched is
// a legacy-chain output only. Binding 8 (write-only radii) was retired.
layout(binding=6) RWStructuredBuffer<int> out_tiles_touched;
#endif
#if USE_EMULATED_INT64
layout(binding=7) RWStructuredBuffer<int32_t> out_rect_tile_space;
#else
layout(binding=7) RWStructuredBuffer<int64_t> out_rect_tile_space;
#endif
layout(binding=9) RWStructuredBuffer<float2> out_xy_vs;
layout(binding=10) RWStructuredBuffer<float> out_depths;
layout(binding=11) RWStructuredBuffer<float4> out_inv_cov_vs;
layout(binding=12) RWStructuredBuffer<float> out_rgb;
layout(binding=13) RWByteAddressBuffer out_overlay_flags;
layout(binding=14) ByteAddressBuffer transform_indices;
layout(binding=15) ByteAddressBuffer node_mask;
layout(binding=16) StructuredBuffer<float4> overlay_params;
layout(binding=17) StructuredBuffer<float4> model_transforms;
#if LFS_PROJECTION_SURVIVORS
// Depth-sort input, appended directly at the compact slot. No sentinel
// pre-fill: only [0, emit_count) is ever sorted.
layout(binding=18) RWStructuredBuffer<uint32_t> out_sort_keys;
#else
// Two-stage sort: per-primitive depth key written only at the success path.
// CPU pre-fills with 0xFFFFFFFFu so invisible primitives sort to the tail.
layout(binding=18) RWStructuredBuffer<uint32_t> out_primitive_depth_keys;
#endif
// LOD index indirection buffer
layout(binding=19) StructuredBuffer<uint32_t> lod_indices;
layout(binding=20) StructuredBuffer<uint32_t> lod_logical_indices;
layout(binding=21) StructuredBuffer<uint32_t> lod_levels;
layout(binding=22) StructuredBuffer<float> lod_weights;
// GPU LoD selector append count; [0] = appended total (may exceed capacity).
layout(binding=23) StructuredBuffer<uint32_t> lod_counts;
#if LFS_PROJECTION_SURVIVORS
// Compact survivor list from the cull prepass; entries are render indices.
layout(binding=24) StructuredBuffer<int32_t> survivors;
// [0] = survivor count (written by the cull pass).
layout(binding=25) StructuredBuffer<uint32_t> survivor_count;
// Depth-sort ids; out_sort_ids[slot] = slot, so the sorted ids are slots.
layout(binding=26) RWStructuredBuffer<int32_t> out_sort_ids;
// [0] = total emitted (may exceed capacity; clamp detection reads this).
layout(binding=27) RWStructuredBuffer<uint32_t> out_emit_count;
// Model-splat index per slot, for bit-per-model-splat selection masks.
layout(binding=28) RWStructuredBuffer<int32_t> out_orig_ids;
#endif
#if LFS_QUANT_POOL
// Per-page dequant frames (lod_pool_quant.hpp PageFrame), bound after every
// variant-specific binding except the deleted mask that follows it.
#if LFS_PROJECTION_SURVIVORS
layout(binding=29) StructuredBuffer<float4> page_frames;
#else
layout(binding=24) StructuredBuffer<float4> page_frames;
#endif
#endif
#if LFS_SHN_Q16
// Per-256-splat float2 (min,max) bounds for pad-dropped q16 SH rest.
// Appended before the deleted-mask binding like page_frames.
#if LFS_PROJECTION_SURVIVORS
layout(binding=29) StructuredBuffer<float2> shN_bounds;
#else
layout(binding=24) StructuredBuffer<float2> shN_bounds;
#endif
#endif

#if LFS_PROJECTION_SURVIVORS
  #if LFS_QUANT_POOL || LFS_SHN_Q16
layout(binding=30) ByteAddressBuffer deleted_mask;
  #else
layout(binding=29) ByteAddressBuffer deleted_mask;
  #endif
#else
  #if LFS_QUANT_POOL || LFS_SHN_Q16
layout(binding=25) ByteAddressBuffer deleted_mask;
  #else
layout(binding=24) ByteAddressBuffer deleted_mask;
  #endif
#endif

#if LFS_CUSTOM_EFFECT
extern struct LfsBoundEffect : _LfsEffects;

// Context of the bound effect for one element, from the custom tail.
LfsContext custom_context(uint binding, float4x4 object_to_world) {
    const uint tail = OVERLAY_PARAM_COUNT;
    const float4 timing = overlay_params[tail + LFS_VK_CUSTOM_TIMING_SLOT];
    const uint view = tail + LFS_VK_CUSTOM_WORLD_TO_VIEW_SLOT;
    LfsContext ctx;
    ctx.time = timing.x;
    ctx.progress = timing.y;
    ctx.softness = timing.z;
    ctx.radius = timing.w;
    ctx.boundsMin = overlay_params[tail + LFS_VK_CUSTOM_BOUNDS_MIN_SLOT].xyz;
    ctx.boundsMax = overlay_params[tail + LFS_VK_CUSTOM_BOUNDS_MAX_SLOT].xyz;
    ctx.center = overlay_params[tail + LFS_VK_CUSTOM_CENTER_SLOT].xyz;
    ctx.objectToWorld = object_to_world;
    ctx.worldToView = float4x4(overlay_params[view], overlay_params[view + 1u],
                               overlay_params[view + 2u], overlay_params[view + 3u]);
    ctx.cameraPosition = overlay_params[tail + LFS_VK_CUSTOM_CAMERA_POSITION_SLOT].xyz;
    ctx.cameraIntrinsics = overlay_params[tail + LFS_VK_CUSTOM_INTRINSICS_SLOT];
    ctx.distortionCoefficients = overlay_params[tail + LFS_VK_CUSTOM_DISTORTION_SLOT];
    const uint4 image = asuint(overlay_params[tail + LFS_VK_CUSTOM_IMAGE_SLOT]);
    ctx.imageSize = image.xy;
    ctx.cameraModel = image.z;
    const uint parameters = tail + LFS_VK_CUSTOM_HEADER_SLOTS + binding * LFS_VK_CUSTOM_PARAMETER_SLOTS;
    for (uint i = 0u; i < LFS_VK_CUSTOM_PARAMETER_SLOTS; ++i)
        ctx.values[i] = overlay_params[parameters + i];
    return ctx;
}

// The effect of the published program set `binding` runs.
uint custom_effect(uint binding) {
    const uint tail = OVERLAY_PARAM_COUNT;
    const uint bindings = asuint(overlay_params[tail + LFS_VK_CUSTOM_HEADER_SLOT]).y;
    const uint effects = tail + LFS_VK_CUSTOM_HEADER_SLOTS + bindings * LFS_VK_CUSTOM_PARAMETER_SLOTS;
    return asuint(overlay_params[effects + binding / 4u])[binding % 4u];
}

[ForceInline]
bool custom_element_finite(LfsElement e) {
    return all(isfinite(e.position)) && all(isfinite(e.scale)) && all(isfinite(e.rotation)) &&
           all(isfinite(e.color)) && isfinite(e.opacity);
}

#if LFS_3DGUT_PROJECTION
// Geometry for the custom 3DGUT raster (custom_effect_layout.inc), bound after
// the deleted mask.
  #if LFS_QUANT_POOL || LFS_SHN_Q16
layout(binding=26) RWStructuredBuffer<float4> out_custom_geometry;
  #else
layout(binding=25) RWStructuredBuffer<float4> out_custom_geometry;
  #endif
#endif
#endif

#if !LFS_PROJECTION_SURVIVORS
// Legacy N-wide variant only: the survivor-list variant never clears, because
// rejected splats simply do not append a compact slot.
[ForceInline]
void clear_forward_projection_output(uint out_idx, uint overlay_flags, uint lod_enabled) {
    write_overlay_byte(out_overlay_flags, out_idx, overlay_flags, lod_enabled);
    out_tiles_touched[out_idx] = 0;
  #if USE_EMULATED_INT64
    out_rect_tile_space[2*out_idx+0] = 0;
    out_rect_tile_space[2*out_idx+1] = 0;
  #else
    out_rect_tile_space[out_idx] = int64_t(0);
  #endif
    out_xy_vs[out_idx] = float2(0.0);
    out_depths[out_idx] = 0.0;
    out_inv_cov_vs[out_idx] = float4(0.0);
    write_t3_float3(float3(0.0), out_idx, out_rgb);
}
#endif


#elif EXPORT_MODE == EXPORT_MODE_VULKAN_BACKWARD

// Input buffers
layout(binding=0) StructuredBuffer<float> xyz_ws;  // 3
layout(binding=1) StructuredBuffer<float4> sh_coeffs;  // 16*3
layout(binding=2) StructuredBuffer<float4> rotations;  // 4
layout(binding=3) StructuredBuffer<float4> scales_opacs;  // 4

layout(binding=4) StructuredBuffer<int> out_tiles_touched;

layout(binding=5) StructuredBuffer<float2> v_output_xy_vs;
// layout(binding=6) StructuredBuffer<float> v_output_depths;
layout(binding=7) StructuredBuffer<float4> v_output_inv_cov_vs;
layout(binding=8) StructuredBuffer<float> v_output_rgb;

// Output buffers
layout(binding=9) RWStructuredBuffer<float> v_xyz_ws;  // 3
layout(binding=10) RWStructuredBuffer<float4> v_sh_coeffs;  // 16*3
layout(binding=11) RWStructuredBuffer<float4> v_rotations;  // 4
layout(binding=12) RWStructuredBuffer<float4> v_scales_opacs;  // 4

[ForceInline]
void write_v_xyz_ws(uint32_t g_idx, float3 value) {
    write_t3_float3(value, g_idx, v_xyz_ws);
}

#endif  // EXPORT_MODE == EXPORT_MODE_VULKAN_XWARD

#define no_diff

[shader("compute")]
[numthreads(SUBGROUP_SIZE, 1, 1)]
void main(
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uniform Uniforms uniforms
) {
    uint active_sh = uniforms.active_sh;
    const uint model_transform_count = uniforms.step;
    const uint image_height = uniforms.image_height;
    const uint image_width = uniforms.image_width;
    const uint grid_height = uniforms.grid_height;
    const uint grid_width = uniforms.grid_width;
    const uint camera_height = uniforms.camera_height == 0 ? image_height : uniforms.camera_height;
    const uint camera_width = uniforms.camera_width == 0 ? image_width : uniforms.camera_width;
    const uint camera_model = base_camera_model(uniforms.camera_model);
    const float4x4 world_view_transform = (uniforms.world_view_transform);

#if LFS_PROJECTION_SURVIVORS
    // Indirect dispatch over the survivor list. The cull pass already applied
    // the LoD exact-count cut and rejected invalid LoD entries; both checks
    // below are kept as cheap defensive guards only.
    const uint survivor_idx = dispatchThreadID.x;
    if (survivor_idx >= survivor_count[0])
        return;
    uint g_idx = uint(survivors[survivor_idx]);
    uint render_idx = g_idx;
#else
    uint g_idx = dispatchThreadID.x;
    uint render_idx = g_idx;
    const uint out_idx = render_idx;

    if (g_idx >= uniforms.num_splats)
        return;
#endif

    // LOD indirection
    const bool lod_active = (uniforms.lod_enabled & 1u) != 0u;
    uint logical_idx = g_idx;
    if (lod_active) {
      #if EXPORT_MODE == EXPORT_MODE_VULKAN_FORWARD && !LFS_PROJECTION_SURVIVORS
        if ((uniforms.lod_enabled & 32u) != 0u) {
            const uint valid = min(lod_counts[0], uniforms.lod_count);
            if (render_idx >= valid) {
                clear_forward_projection_output(out_idx, 0u, uniforms.lod_enabled);
                return;
            }
        }
      #endif
        g_idx = lod_indices[render_idx];
        if (g_idx == 0xffffffffu || g_idx >= uniforms.model_num_splats) {
          #if EXPORT_MODE == EXPORT_MODE_VULKAN_FORWARD && !LFS_PROJECTION_SURVIVORS
            clear_forward_projection_output(out_idx, 0u, uniforms.lod_enabled);
          #endif
            return;
        }
        logical_idx = (uniforms.lod_enabled & 8u) != 0u
            ? lod_logical_indices[render_idx]
            : g_idx;
    }

  #if EXPORT_MODE == EXPORT_MODE_VULKAN_FORWARD
    if ((uniforms.lod_enabled & 128u) != 0u && read_byte(deleted_mask, g_idx) != 0u) {
      #if !LFS_PROJECTION_SURVIVORS
        clear_forward_projection_output(out_idx, 0u, uniforms.lod_enabled);
      #endif
        return;
    }
  #endif

  #if EXPORT_MODE == EXPORT_MODE_VULKAN_BACKWARD
    // no overlap
    bool is_zero_grad = (out_tiles_touched[g_idx] == 0);
  #if EARLY_RETURN_ON_ZERO_GRAD
    // set gradient to zero and early return
    if (is_zero_grad) {
        write_v_xyz_ws(g_idx, float3(0.0));
        #if SH_REORDER_SIZE <= 1
          for (int i = 0; i < 12; i++)
              v_sh_coeffs[12*g_idx+i] = float4(0.0);
        #else
          uint32_t base = (g_idx/SH_REORDER_SIZE) * (12*SH_REORDER_SIZE);
          uint32_t offset = g_idx%SH_REORDER_SIZE;
          for (int i = 0; i < 12; i++)
              v_sh_coeffs[base+SH_REORDER_SIZE*i+offset] = float4(0.0);
        #endif  // SH_REORDER_SIZE
        v_rotations[g_idx] = float4(0.0);
        v_scales_opacs[g_idx] = float4(0.0);
        return;
    }
  #endif  // EARLY_RETURN_ON_ZERO_GRAD
  #endif  // EXPORT_MODE == EXPORT_MODE_VULKAN_BACKWARD

    // load stuff
    Camera cam = no_diff load_camera(world_view_transform,
        uniforms.fx, uniforms.fy, uniforms.cx, uniforms.cy,
        camera_model, uniforms.dist_coeffs,
        camera_height, camera_width);
  #if EXPORT_MODE == EXPORT_MODE_VULKAN_FORWARD
    #if LFS_QUANT_POOL
    Gaussian_3D gauss = load_gaussian_split_quant(
        g_idx, xyz_ws, sh0, shN, rotations,
        scaling_raw, opacity_raw,
        page_frames,
        uniforms.lod_page_splats,
        uniforms.lod_enabled,
        active_sh,
        uniforms.shN_layout_slots
      );
    #elif LFS_SHN_Q16
    Gaussian_3D gauss = load_gaussian_split(
        g_idx, xyz_ws, sh0, uniforms.shN_address, shN_bounds, rotations,
        scaling_raw, opacity_raw,
        uniforms.lod_enabled,
        active_sh,
        uniforms.shN_layout_slots
      );
    #elif LFS_SHN_F16
    Gaussian_3D gauss = load_gaussian_split(
        g_idx, xyz_ws, sh0, uniforms.shN_address, rotations,
        scaling_raw, opacity_raw,
        uniforms.lod_enabled,
        active_sh,
        uniforms.shN_layout_slots
      );
    #else
    Gaussian_3D gauss = load_gaussian_split(
        g_idx, xyz_ws, sh0, shN, rotations,
        scaling_raw, opacity_raw,
        uniforms.lod_enabled,
        active_sh,
        uniforms.shN_layout_slots
      );
    #endif
#if !LFS_REVEAL
    if (lod_active && (uniforms.lod_enabled & 16u) != 0u) {
        gauss.opacities *= clamp(lod_weights[render_idx], 0.0f, 1.0f);
    }
#endif
  #else
    #if EXPORT_MODE == EXPORT_MODE_VULKAN_BACKWARD && !EARLY_RETURN_ON_ZERO_GRAD
    Gaussian_3D gauss = load_zero_gaussian();
    if (!is_zero_grad) gauss = load_gaussian(
    #else
    Gaussian_3D gauss = load_gaussian(
    #endif
        g_idx, xyz_ws, sh_coeffs, rotations,
        scales_opacs,
        active_sh
      );
  #endif

#if EXPORT_MODE == EXPORT_MODE_VULKAN_FORWARD
    const SplatActiveState active_state = compute_splat_active_state(
        logical_idx, gauss.xyz_ws, model_transform_count,
        transform_indices, node_mask, overlay_params, model_transforms);
    uint overlay_flags = active_state.overlay_flags;
    uint model_transform_base = active_state.model_transform_base;
    bool model_transform_enabled = active_state.model_transform_enabled;
    // Coefficients retain their full storage layout. The fourth transform row
    // carries a per-node evaluation cap, avoiding loss of inactive source SH.
    if (model_transform_enabled) {
        float node_sh_code = model_transforms[model_transform_base + 3u].x;
        if (node_sh_code >= 1.0f && node_sh_code <= 4.0f) {
            active_sh = min(active_sh, uint(node_sh_code) - 1u);
        }
    }
    float3 mean_ws = active_state.mean_ws;

    if (!active_state.active) {
      #if LFS_PROJECTION_SURVIVORS
        return;
      #else
        clear_forward_projection_output(out_idx, overlay_flags, uniforms.lod_enabled);
        return;
      #endif
    }
#endif

    const bool spark_rad_opacity_path = (uniforms.lod_enabled & 4u) != 0u;

#if EXPORT_MODE == EXPORT_MODE_VULKAN_FORWARD
    if (uniforms.splat_render_profile == 1u && !spark_rad_opacity_path) {
        gauss.rotations = lfsPortalCompactRotation(gauss.rotations);
        gauss.scales = lfsPortalCompactScales(gauss.scales);
        gauss.opacities = lfsPortalCompactOpacity(gauss.opacities);
    }
#if LFS_CUSTOM_EFFECT && LFS_3DGUT_PROJECTION
    const float4 gut_source_rotation = gauss.rotations;
    const float3 gut_source_scale = gauss.scales;
    const float gut_source_opacity = gauss.opacities;
#endif
#if LFS_REVEAL
    float4 reveal = overlay_params[OVERLAY_PARAM_REVEAL];
    float reveal_color = 1.0f;
    float reveal_color_add = 0.0f;
    float reveal_color_multiplier = 1.0f;
    float3 reveal_edge_rgb = float3(0.0f);
    float reveal_grayscale = 0.0f;
    if (overlay_enabled(reveal.x)) {
        float4 bounds = overlay_params[OVERLAY_PARAM_REVEAL_EFFECT_BOUNDS];
        LfsRevealEffect effect = lfs_reveal_effect(mean_ws, gauss.scales, reveal, bounds);
        if (effect.scale_mix <= 0.0001f && effect.seed_scale <= 0.0001f) {
          #if LFS_PROJECTION_SURVIVORS
            return;
          #else
            clear_forward_projection_output(out_idx, overlay_flags, uniforms.lod_enabled);
            return;
          #endif
        }
        gauss.opacities = lerp(0.3f, gauss.opacities, effect.color_mix) * effect.opacity_multiplier + effect.color_add;
        gauss.scales = gauss.scales * effect.scale_mix + effect.seed_scale;
        float4 q = gauss.rotations;
        float c = cos(effect.spin*0.5f), s = sin(effect.spin*0.5f);
        gauss.rotations = float4(c*q.x-s*q.z, c*q.y+s*q.w, c*q.z+s*q.x, c*q.w-s*q.y);
        reveal_color = effect.color_mix;
        reveal_color_multiplier = effect.opacity_multiplier;
        reveal_color_add = effect.color_add;
        reveal_edge_rgb = effect.edge_rgb;
        reveal_grayscale = effect.grayscale;
        if (int(round(bounds.x)) == 11 && reveal.w < 1.0f) {
            // The light follows the viewing position.
            float4x3 view = transpose(cam.world_view_transform);
            float3 eye = -mul(float3x3(view), view[3]);
            float range = max(length(float2(bounds.w, max(abs(reveal.y), abs(reveal.z)))), 0.0001f);
            float fade = saturate((length(mean_ws - eye) - range * 0.1f) / (range * 0.02f));
            reveal_grayscale = fade * (1.0f - smoothstep(0.9f, 1.0f, reveal.w));
        }
        mean_ws = effect.position;
    }
#if LFS_CUSTOM_EFFECT
    // One evaluation of the binding chain after the built-in geometry and color
    // stages. SH is evaluated before the chain and its color is final: a moved
    // element keeps the view-dependent color of its position before the
    // chain. Projection normalizes the rotation as it does stored ones.
    const uint4 custom = custom_chain(overlay_params, active_state.node_idx);
    const bool custom_bound = custom_chain_bound(custom);
    float3 custom_rgb = float3(0.0f);
  #if LFS_3DGUT_PROJECTION
    bool custom_moved = false;
    bool custom_reshaped = false;
    bool custom_faded = false;
  #endif
    if (custom_bound) {
        LFS_SOURCE_VIEW_DIRECTION(mean_ws, cam, model_transforms, model_transform_base, model_transform_enabled)
        custom_rgb = compute_color_from_sh_coeffs(gauss.sh_coeffs, dir, active_sh);
        LFS_REVEAL_SHADE(custom_rgb, reveal_color, reveal_color_multiplier, reveal_color_add,
                         reveal_grayscale, reveal_edge_rgb)
        const LfsElement element = {mean_ws, gauss.scales, gauss.rotations, custom_rgb, gauss.opacities,
                                    float3(0.0f), logical_idx, custom.w, 0u};
        const float4x4 object_to_world = model_transform_enabled
            ? float4x4(model_transforms[model_transform_base], model_transforms[model_transform_base + 1u],
                       model_transforms[model_transform_base + 2u], float4(0.0f, 0.0f, 0.0f, 1.0f))
            : float4x4(1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
                       0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f);
        LfsElement result = element;
        for (uint i = 0u; i < 3u; ++i) {
            if (custom[i] == LFS_VK_CUSTOM_NONE)
                continue;
            LfsBoundEffect bound;
            result = bound.apply(custom_effect(custom[i]), result, custom_context(custom[i], object_to_world));
            // Host metadata is read-only.
            result.normal = element.normal;
            result.index = element.index;
            result.objectId = element.objectId;
            result.kind = element.kind;
        }
        if (!custom_element_finite(result)) {
          #if LFS_PROJECTION_SURVIVORS
            return;
          #else
            clear_forward_projection_output(out_idx, overlay_flags, uniforms.lod_enabled);
            return;
          #endif
        }
        // Scales are positive and bounded like loaded ones.
        result.scale = min(abs(result.scale), float3(exp(MAX_RAW_SCALE)));
        result.opacity = max(result.opacity, 0.0f);
      #if LFS_3DGUT_PROJECTION
        custom_moved = any(result.position != element.position);
        custom_reshaped = any(result.scale != element.scale) || any(result.rotation != element.rotation);
        custom_faded = result.opacity != element.opacity;
      #endif
        mean_ws = result.position;
        gauss.scales = result.scale;
        gauss.rotations = result.rotation;
        gauss.opacities = result.opacity;
        custom_rgb = result.color;
    }
  #if LFS_3DGUT_PROJECTION
    // The custom raster's geometry: the legacy raster's built-in reconstruction
    // from the source attributes, with what the effect changed taken from it.
    float3 gut_center = active_state.mean_ws;
    float3x3 gut_rows = gut_inverse_scale_rotation(gut_source_rotation, gut_source_scale);
    float gut_opacity = gut_source_opacity;
    if (overlay_enabled(reveal.x)) {
        float3 row_scales = 1.0f / max(float3(length(gut_rows[0]), length(gut_rows[1]), length(gut_rows[2])), 1e-8f);
        float4 bounds = overlay_params[OVERLAY_PARAM_REVEAL_EFFECT_BOUNDS];
        LFS_REVEAL_GUT(gut_center, gut_rows, gut_opacity, row_scales, reveal, bounds)
    }
    if (custom_moved)
        gut_center = mean_ws;
    if (custom_reshaped)
        gut_rows = gut_inverse_scale_rotation(gauss.rotations, gauss.scales);
    if (custom_faded)
        gut_opacity = gauss.opacities;
    float3x3 inv_linear;
    if (model_transform_enabled &&
        inverse_3x3(linear_transform_rows(model_transforms, model_transform_base), inv_linear))
        gut_rows = mul(gut_rows, inv_linear);
  #endif
#endif
    if (lod_active && (uniforms.lod_enabled & 16u) != 0u)
        gauss.opacities *= clamp(lod_weights[render_idx], 0.0f, 1.0f);
#endif // LFS_REVEAL
#endif

    // projection (differentiable)
  #if EXPORT_MODE != EXPORT_MODE_VULKAN_BACKWARD
    // forward
    // Project in the source viewport's pixel units so fixed dilation and the
    // 512-pixel covariance cap do not shrink splats in high-resolution exports.
    // Rescale the footprint before binning into the full-resolution tile grid.
    const float rasterization_scale = uniforms.rasterization_scale > 0.0f
        ? uniforms.rasterization_scale : 1.0f;
    Camera projection_cam = cam;
    if (rasterization_scale != 1.0f) {
        projection_cam.fx /= rasterization_scale;
        projection_cam.fy /= rasterization_scale;
        projection_cam.cx /= rasterization_scale;
        projection_cam.cy /= rasterization_scale;
        projection_cam.W = max(1, int(round(float(cam.W) / rasterization_scale)));
        projection_cam.H = max(1, int(round(float(cam.H) / rasterization_scale)));
    }
  #if EXPORT_MODE == EXPORT_MODE_VULKAN_FORWARD
    const float4 clip_visibility = overlay_params[OVERLAY_PARAM_VISIBILITY_FLAGS];
    const float clip_near = clip_visibility.y;
    const float clip_far = clip_visibility.z;
    const bool clip_enabled = overlay_enabled(clip_visibility.w);
  #else
    const float clip_near = 0.0f;
    const float clip_far = 0.0f;
    const bool clip_enabled = false;
  #endif
  #if LFS_3DGUT_PROJECTION
    // Reveal and custom-effect variants keep the plain 3DGUT path (the effect runs in its projection).
    const bool rayquad_projection = LFS_REVEAL == 0 && LFS_CUSTOM_EFFECT == 0 &&
        is_rayquad_mode(uniforms.camera_model) &&
        projection_cam.model == int(CameraModel::PINHOLE) &&
        uniforms.splat_render_profile == 0u && !spark_rad_opacity_path;
    Splat_2D_Vertex splat = rayquad_projection
        ? project_gaussian_to_camera_rayquad(gauss, projection_cam, active_sh, mean_ws, model_transforms,
                                             model_transform_base, model_transform_enabled, uniforms.depth_offset,
                                             clip_near, clip_far, clip_enabled)
        : project_gaussian_to_camera_gut(
        gauss,
        projection_cam,
        active_sh,
        mean_ws,
        model_transforms,
        model_transform_base,
        model_transform_enabled,
        // Portal GUT keeps its 0.3 dilation and raw opacity when AA is enabled.
        (uniforms.mip_filter & 1u) != 0u &&
            (uniforms.splat_render_profile != 1u || spark_rad_opacity_path),
        uniforms.depth_offset,
        clip_near,
        clip_far,
        clip_enabled);
  #else
    Splat_2D_Vertex splat = project_gaussian_to_camera_model(
        gauss,
        projection_cam,
        active_sh,
        mean_ws,
        model_transforms,
        model_transform_base,
        model_transform_enabled,
        (uniforms.mip_filter & 1u) != 0u,
        spark_rad_opacity_path,
        uniforms.splat_render_profile == 1u && !spark_rad_opacity_path,
        uniforms.depth_offset,
        clip_near,
        clip_far,
        clip_enabled);
  #endif
    if (rasterization_scale != 1.0f) {
        const float variance_scale = rasterization_scale * rasterization_scale;
        splat.xyz_vs.xy = (splat.xyz_vs.xy + 0.5f) * rasterization_scale - 0.5f;
        splat.cov_vs *= variance_scale;
        splat.inv_cov_vs_opac.xyz /= variance_scale;
        splat.det *= variance_scale * variance_scale;
    }
  #else
    // backward
    float2 v_out_xy_vs = is_zero_grad ? float2(0) : v_output_xy_vs[g_idx];
    float v_out_depths = 0.0;
    float4 v_out_inv_cov_vs_opac = is_zero_grad ? float4(0) :
      v_output_inv_cov_vs[g_idx];
    float3 v_out_rgb = is_zero_grad ? float3(0) :
      float3(read_t3_float3(g_idx, v_output_rgb));

    Splat_2D_Vertex v_splat = {
        float3(v_out_xy_vs, v_out_depths),  // xyz_vs
        v_out_rgb,  // rgb
        float3(0.0),  // cov_vs
        v_out_inv_cov_vs_opac,  // inv_cov_vs
        0.0  // det
    };
    DifferentialPair<Gaussian_3D> v_gauss = diffPair(gauss);
    DifferentialPair<Camera> v_cam = diffPair(cam);
    bwd_diff(project_gaussian_to_camera)(v_gauss, v_cam, active_sh, v_splat);
  #endif

    // radii, bounds, number of tiles
#if EXPORT_MODE != EXPORT_MODE_VULKAN_BACKWARD
    if (!full_frame_binning(uniforms)) {
        splat.xyz_vs.xy -= float2(uniforms.render_origin_x, uniforms.render_origin_y);
    }

    float opacity_threshold = ALPHA_THRESHOLD;
#if EXPORT_MODE == EXPORT_MODE_VULKAN_FORWARD
    if (uniforms.splat_render_profile == 1u && !spark_rad_opacity_path)
        opacity_threshold = 1.0f / 255.0f;
#endif
    if (!splat_depth_in_clip_range(splat.xyz_vs.z, uniforms.depth_offset, clip_near, clip_far, clip_enabled) ||
        splat.inv_cov_vs_opac.w <= opacity_threshold ||
        splat.det <= 0.0
    ) {
        #if EXPORT_MODE == EXPORT_MODE_VULKAN_FORWARD && !LFS_PROJECTION_SURVIVORS
            clear_forward_projection_output(out_idx, overlay_flags, uniforms.lod_enabled);
        #endif
        return;
    }

    Splat_2D_Vertex splat_dist = splat;
#if LFS_3DGUT_PROJECTION && EXPORT_MODE == EXPORT_MODE_VULKAN_FORWARD
    if (uniforms.splat_render_profile == 1u && !spark_rad_opacity_path) {
        // An ellipse with twice the billboard covariance contains its four
        // corners. Keep the raw covariance for the exact fragment bound.
        splat_dist.inv_cov_vs_opac.xyz = portal_gut_bin_inverse(splat.inv_cov_vs_opac.xyz, cam.W, cam.H);
        splat_dist.cov_vs = compute_inverse(splat_dist.inv_cov_vs_opac.xyz);
        splat_dist.det = compute_det(splat_dist.cov_vs);
    }
#endif

    float radius = splat_radius(splat_dist.cov_vs.xyz, splat_dist.det);
    bool equirectangular_camera = is_equirectangular_camera(cam);

  #if TILE_CULLING_MODE == 0
    float2 radii = float2(radius);
  #else
  #if LFS_3DGUT_PROJECTION && EXPORT_MODE == EXPORT_MODE_VULKAN_FORWARD
    float extend = spark_rad_opacity_path
        ? sqrt(2.0f * power_threshold_for_spark_rad_opacity(gauss.opacities))
        : extend_from_opacity(gauss.opacities);
  #else
    float extend = no_diff extend_from_opacity(gauss.opacities);
  #endif
    float2 radii = sqrt(max(splat_dist.cov_vs.xz, float2(0.0f))) * extend;
  #endif
    if (equirectangular_camera) {
        radii.x = min(radii.x, float(camera_width));
        radii.y = min(radii.y, 0.49f * float(camera_height));
    }

    // GUT keeps a local tile grid, but crops the full-image rectangle only
    // after choosing its ellipse scan axis. Both count and emission use it.
    const bool banded_gut = full_frame_binning(uniforms) && is_gut_projection_mode(uniforms.camera_model);
    const uint bin_grid_width = banded_gut ? (camera_width + TILE_WIDTH - 1u) / TILE_WIDTH : grid_width;
    const uint bin_grid_height = banded_gut ? (camera_height + TILE_HEIGHT - 1u) / TILE_HEIGHT : grid_height;
    rectangle rect_tile_space = equirectangular_camera
        ? get_wrapped_rectangle_tile_space(splat_dist.xyz_vs.xy, radii, bin_grid_height, bin_grid_width)
        : get_rectangle_tile_space(splat_dist.xyz_vs.xy, radii, bin_grid_height, bin_grid_width);
    const rectangle render_rect = banded_gut ? clip_to_render_grid(rect_tile_space, uniforms) : rect_tile_space;

    int32_t n_tiles = int32_t(render_rect.max_x - render_rect.min_x) * int32_t(render_rect.max_y - render_rect.min_y);
    if (n_tiles == 0) {
        #if EXPORT_MODE == EXPORT_MODE_VULKAN_FORWARD && !LFS_PROJECTION_SURVIVORS
            clear_forward_projection_output(out_idx, overlay_flags, uniforms.lod_enabled);
        #endif
        return;
    }

  #if TILE_CULLING_MODE == 2
    if (!equirectangular_camera) {
        n_tiles = no_diff count_ellipse_grid_overlaps(
            splat_dist.xyz_vs.xy, splat_dist.inv_cov_vs_opac.xyz/(extend*extend),
            render_rect,
            rect_tile_space.max_y - rect_tile_space.min_y <= rect_tile_space.max_x - rect_tile_space.min_x
        );
    }
  #endif

#if LFS_PROJECTION_SURVIVORS
    // TILE_CULLING_MODE == 2 can refine n_tiles to zero after the bbox check.
    if (n_tiles == 0)
        return;

    // Wave-aggregated compact-slot allocation. Lanes that early-returned are
    // inactive, so the ballot counts exactly the emitting lanes. out_emit_count
    // keeps the unclamped total for overflow detection; writes are clamped to
    // capacity (uniforms.sort_capacity carries the visible capacity here).
    const uint emit_in_wave = WaveActiveCountBits(true);
    const uint lane_offset = WavePrefixCountBits(true);
    uint wave_base = 0;
    if (WaveIsFirstLane()) {
        InterlockedAdd(out_emit_count[0], emit_in_wave, wave_base);
    }
    wave_base = WaveReadLaneFirst(wave_base);
    const uint out_idx = wave_base + lane_offset;
    if (out_idx >= uniforms.sort_capacity)
        return;

  #if USE_EMULATED_INT64
    out_rect_tile_space[2*out_idx+0] = (int32_t)rect_tile_space.min_x | ((int32_t)rect_tile_space.min_y << 16);
    out_rect_tile_space[2*out_idx+1] = (int32_t)rect_tile_space.max_x | ((int32_t)rect_tile_space.max_y << 16);
  #else
    out_rect_tile_space[out_idx] = reinterpret<int64_t>(rect_tile_space);
  #endif

    // Same depth key as the N-wide path; ids are slots, so after the
    // depth radix sort the sorted ids index the compact outputs directly.
    float sort_metric = no_diff splat_sort_metric(mean_ws, splat.xyz_vs.z, cam);
    out_sort_keys[out_idx] = reinterpret<uint32_t>(sort_metric);
    out_sort_ids[out_idx] = int32_t(out_idx);
    out_orig_ids[out_idx] = int32_t(logical_idx);
#else
    out_tiles_touched[out_idx] = n_tiles;
  #if USE_EMULATED_INT64
    out_rect_tile_space[2*out_idx+0] = (int32_t)rect_tile_space.min_x | ((int32_t)rect_tile_space.min_y << 16);
    out_rect_tile_space[2*out_idx+1] = (int32_t)rect_tile_space.max_x | ((int32_t)rect_tile_space.max_y << 16);
  #else
    out_rect_tile_space[out_idx] = reinterpret<int64_t>(rect_tile_space);
  #endif

    if (n_tiles == 0) {
        write_overlay_byte(out_overlay_flags, out_idx, overlay_flags, uniforms.lod_enabled);
        return;
    }

    // Two-stage sort: radial distance squared as the depth key, matching the
    // CUDA reference (`gsplat_fwd/kernels_forward.cuh: primitive_depth_keys[...]
    // = __float_as_uint(radial_sort_metric)`); orthographic views use the
    // shifted axial depth. Float-as-uint preserves monotonic order for
    // non-negative values, so the radix sort sees a canonical front-to-back
    // ordering. Invisible primitives keep the 0xFFFFFFFFu sentinel pre-filled
    // on the host.
    float sort_metric = no_diff splat_sort_metric(mean_ws, splat.xyz_vs.z, cam);
    out_primitive_depth_keys[out_idx] = reinterpret<uint32_t>(sort_metric);
#endif  // LFS_PROJECTION_SURVIVORS

#endif  // EXPORT_MODE != EXPORT_MODE_VULKAN_BACKWARD

#if EXPORT_MODE == EXPORT_MODE_VULKAN_FORWARD

#if LFS_CUSTOM_EFFECT
    // Unbound elements take SH here, after the visibility tests, as legacy
    // projection does. Its own color is unused in custom hosts.
    if (!custom_bound) {
        LFS_SOURCE_VIEW_DIRECTION(mean_ws, cam, model_transforms, model_transform_base, model_transform_enabled)
        custom_rgb = compute_color_from_sh_coeffs(gauss.sh_coeffs, dir, active_sh);
        LFS_REVEAL_SHADE(custom_rgb, reveal_color, reveal_color_multiplier, reveal_color_add,
                         reveal_grayscale, reveal_edge_rgb)
    }
    splat.rgb = custom_rgb;
  #if LFS_3DGUT_PROJECTION
    const uint geometry = out_idx * LFS_VK_CUSTOM_GEOMETRY_FLOAT4S;
    out_custom_geometry[geometry] = float4(gut_center, gut_opacity);
    out_custom_geometry[geometry + 1u] = float4(gut_rows[0], 0.0f);
    out_custom_geometry[geometry + 2u] = float4(gut_rows[1], 0.0f);
    out_custom_geometry[geometry + 3u] = float4(gut_rows[2], 0.0f);
  #endif
#elif LFS_REVEAL
    LFS_REVEAL_SHADE(splat.rgb, reveal_color, reveal_color_multiplier, reveal_color_add,
                     reveal_grayscale, reveal_edge_rgb)
#endif
    if ((uniforms.lod_enabled & 2u) != 0u) {
        const float3 debug_rgb = lod_debug_color(lod_levels[render_idx]);
        splat.rgb *= debug_rgb;
    }

    out_xy_vs[out_idx] = splat.xyz_vs.xy;
    out_depths[out_idx] = splat.xyz_vs.z - uniforms.depth_offset;
    out_inv_cov_vs[out_idx] = splat.inv_cov_vs_opac;
    if (uniforms.splat_render_profile == 1u && !spark_rad_opacity_path) {
        splat.rgb = lfsPortalCompactColor(splat.rgb);
    }
    if (uniforms.splat_render_profile == 1u && uniforms.color_tonemapping != 0u) {
        splat.rgb = lfsDisplaySplat(splat.rgb, uniforms.color_tonemapping, uniforms.color_exposure);
    }
    write_t3_float3(splat.rgb, out_idx, out_rgb);
    write_overlay_byte(out_overlay_flags, out_idx, overlay_flags, uniforms.lod_enabled);

#elif EXPORT_MODE == EXPORT_MODE_VULKAN_BACKWARD

    write_v_xyz_ws(g_idx, v_gauss.d.xyz_ws);
    write_spherical_harmonics_coeffs_grads(
      v_gauss.d.sh_coeffs, g_idx, v_sh_coeffs, active_sh, step);
    v_rotations[g_idx] = v_gauss.d.rotations;
    v_scales_opacs[g_idx] = float4(v_gauss.d.scales, v_gauss.d.opacities);

#endif
}

#endif  // NO_MAIN
